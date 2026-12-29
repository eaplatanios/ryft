use std::borrow::Cow;
use std::collections::HashMap;
use std::mem::take;
use std::ops::Range;

use crate::renderers::conversations::{
    ContentPart, Conversation, MediaKind, Message, MessagePart, ReasoningEffort, Region, RenderedConversation,
    RenderedConversationBuilder, ResponseTokens, Role, ToolOutput, ToolResult,
};
use crate::renderers::json::{JsonError, JsonFormat, JsonReader, JsonValue, write_string};
use crate::renderers::responses::{
    ArgumentSyntax, ResponseFormat, ResponseParser, ResponsePartKind, ResponsePiece, ResponseWriter, ToolCallDelta,
    ValueDelta, push_json_argument,
};
use crate::renderers::{Renderer, RendererError, impl_render_methods, require_special_token};
use crate::{Annotations, TokenId, Tokenizer, Tokens};

/// String delimiter in tool declarations, calls and results.
const QUOTE: &str = "<|\"|>";

/// Instruction-tuned [Gemma 4 template](https://huggingface.co/collections/google/gemma-4) that a [`GemmaRenderer`]
/// implements. The templates differ in the generation prompt, in whether they accept audio and in their context length.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum GemmaTemplate {
    /// E2B, which accepts audio and adds no thought channel to the generation prompt.
    V4E2B,

    /// E4B, which accepts audio and adds no thought channel to the generation prompt.
    V4E4B,

    /// 12B Unified, which accepts audio.
    V4_12BUnified,

    /// 26B-A4B, which rejects audio.
    V4_26BA4B,

    /// 31B, which rejects audio.
    V4_31B,
}

impl GemmaTemplate {
    /// Returns the maximum context length of the template in tokens.
    #[inline]
    pub fn maximum_sequence_length(self) -> usize {
        match self {
            Self::V4E2B | Self::V4E4B => 131_072,
            Self::V4_12BUnified | Self::V4_26BA4B | Self::V4_31B => 262_144,
        }
    }
}

/// [`Renderer`] for instruction-tuned Gemma 4 models, including tool declarations, calls and responses. It implements
/// the [chat template] of revision `68abe48010cb` (2026-07-15) of `google/gemma-4-31b-it`, which the Unified 12B and
/// 26B-A4B releases share. Use [`Renderer::render`] for completed turns and [`Renderer::render_prompt`] for the context
/// immediately before sampling.
///
/// A leading system or developer message supplies the instructions of the system turn. The renderer accepts
/// instructions only at the beginning of the conversation.
///
/// The generation prompt supplies the model header except after tool calls, where it appends nothing or opens only
/// the thought channel if the calls have results and thinking is enabled. This rule also applies when the assistant
/// supplied text alongside calls and the template closed the turn after that text. [`GemmaTemplate::V4E2B`] and
/// [`GemmaTemplate::V4E4B`] omit the empty thought channel that the larger models append to the header when
/// thinking is disabled.
///
/// Thinking is disabled by default. Set [`ReasoningEffort::Named`] to `enabled` to insert the thinking instruction
/// or `none` to disable it. The template retains separate reasoning only for assistant messages after the last user
/// message, and [`Self::with_preserve_reasoning`] also retains it for earlier tool calls.
///
/// The supervision mask marks model output, including the stop token. Turn headers, observations, media features and
/// newlines after completed turns are context. Supply feature counts from the corresponding processor. Images occupy
/// a single contiguous span. Audio is supported on E2B, E4B and Unified 12B.
///
/// Each sampled video frame occupies one span preceded by its timestamp in `MM:SS` format. The renderer truncates
/// fractional seconds, so frames within the same second share a label. Use [`ContentPart::video`] for the uniform
/// frame size of the release processor. Ryft also supports [`ContentPart::Video`] with different counts per frame.
///
/// Tools use typed parameter schemas. A [return schema](crate::Tool::with_return_schema) must declare an object.
/// The template includes its description and type but omits its properties. It declares deferred functions too. The
/// renderer rejects namespaces. The literal string delimiter `<|"|>` cannot be escaped in a tool payload, and a `null`
/// argument is spelled as in JSON.
///
/// Consecutive assistant messages, with the tool results between them, form one model turn that only the last of them
/// ends. That turn stays open if it ends with tool results and no content at the end of the conversation.
///
/// # Message Parts
///
/// The template writes the parts of an assistant message in a fixed order, and the results of its tool calls, which are
/// in the [`Role::Tool`] messages after it, come before its text:
///
/// ```text
/// Messages                                 Tokens of the turn
/// ────────────────────────────────────     ──────────────────────────────────────────────────────────
/// Assistant  Reasoning("Hm")               <|channel>thought\nHm\n<channel|>
///            Text("Let me look.") ───┐
///            ToolCall(f({}))         │     <|tool_call>call:f{}<tool_call|>
/// Tool       ToolResult("A")         │     <|tool_response>response:f{value:<|"|>A<|"|>}<tool_response|>
///                                    └───► Let me look.
/// ```
///
/// The renderer keeps this order, so text before or between tool calls moves behind them. It rejects reasoning after
/// another part, because the format has no place for it. To put text, or more reasoning, after specific results, start
/// a new assistant message there.
///
/// The format has no commentary, so the renderer rejects it.
///
/// A result is text or JSON. The template writes text and JSON values other than objects as `{value:…}` and the entries
/// of a JSON object as `{key:…}` in sorted order. The renderer rejects failed results because the template cannot mark
/// them, so put the error into the output of a result instead. If the calls have identifiers or there are several of
/// them, identify each result with [`ToolResult::with_call_id`] matching a unique [`crate::ToolCall::with_id`]. The
/// template calls the function `unknown` if the only call has another identifier than its result and the result has
/// no name.
///
/// An [incomplete message](Message::with_is_complete) starts after the generation prompt for the messages before it,
/// and its last part stays open if it is text or reasoning. The text is trimmed at both ends, like all other text.
/// Because the format writes text last, no tool call can follow the text of an incomplete message. Reasoning in it
/// requires that thinking is enabled, since the generation prompt can otherwise contain an empty thought channel.
///
/// # Sampled Tokens
///
/// An assistant message with [sampled tokens](Message::with_sampled_tokens) is the context that
/// [`Renderer::render_prompt`] appends for the messages before it, followed by its tokens. They take the place of its
/// thought channel, tool calls and content, including the stop token, which decides what follows them.
///
///   - After `<|tool_response>`, the sampled marker starts the first result. Give each result a non-empty
///     [name](ToolResult::with_name) or a [call identifier](ToolResult::with_call_id) matching one unique call of the
///     sampled assistant message. Alternatively, omit both fields from all results and supply one result per call, in
///     order. This works with the message returned by [`Renderer::parse`], whose tool calls have no identifiers.
///   - After `<turn|>`, the renderer appends the newline that follows a completed turn as context.
///   - After `<eos>`, no message can follow and no prompt can be rendered.
///   - If sampling ended before a stop token and another message follows, the renderer appends `<turn|>` and a newline
///     as context, after a `<channel|>` if the sampled tokens end inside the thought channel. Neither a prompt nor
///     other sampled tokens can follow such tokens directly. To continue sampling instead, mark the message as
///     [incomplete](Message::with_is_complete).
///
/// Sampled tokens keep their thought channel in the context of later turns, unlike the reasoning of the other assistant
/// messages. A later user message removes that reasoning, which changes the tokens before any sampled tokens that
/// follow it. Keep the sampled tokens of every response of a conversation so that its prompts extend one another.
///
/// # Parsing
///
/// The prompt can open a thought channel after tool results, so use [`Renderer::response_parser`] with the prompt to
/// parse a response. Without the prompt, [`Renderer::parse`] recognizes reasoning before a lone `<channel|>` but cannot
/// distinguish an unfinished thought from visible text if the model never closes that channel. After the optional
/// thought channel, both accept text and tool calls in any order and recognize Gemma's unquoted argument keys.
///
/// [chat template]: https://huggingface.co/google/gemma-4-31B-it/blob/68abe48010cb/chat_template.jinja
#[derive(Clone, Debug)]
pub struct GemmaRenderer<T: Tokenizer> {
    /// Tokenizer for the instruction-tuned checkpoint.
    tokenizer: T,

    /// Chat template of the checkpoint.
    template: GemmaTemplate,

    /// Whether the reasoning of tool calls before the last user message is rendered.
    preserve_reasoning: bool,

    /// Identifiers of the special tokens of the format.
    special_tokens: GemmaSpecialTokens,

    /// End of sequence, end of turn and start of tool response, in generation configuration order.
    stop_tokens: [TokenId; 3],
}

impl<T: Tokenizer> GemmaRenderer<T> {
    /// Creates a [`GemmaRenderer`] without preserved reasoning for the instruction-tuned release `template` that uses
    /// `tokenizer`, which must have all the special tokens of the format.
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::MissingSpecialToken`] if the tokenizer lacks a required special token.
    pub fn new(tokenizer: T, template: GemmaTemplate) -> Result<Self, RendererError> {
        let special_tokens = GemmaSpecialTokens {
            sequence_start: require_special_token(&tokenizer, "<bos>")?,
            sequence_end: require_special_token(&tokenizer, "<eos>")?,
            turn_start: require_special_token(&tokenizer, "<|turn>")?,
            turn_end: require_special_token(&tokenizer, "<turn|>")?,
            think: require_special_token(&tokenizer, "<|think|>")?,
            channel_start: require_special_token(&tokenizer, "<|channel>")?,
            channel_end: require_special_token(&tokenizer, "<channel|>")?,
            tool_start: require_special_token(&tokenizer, "<|tool>")?,
            tool_end: require_special_token(&tokenizer, "<tool|>")?,
            tool_call_start: require_special_token(&tokenizer, "<|tool_call>")?,
            tool_call_end: require_special_token(&tokenizer, "<tool_call|>")?,
            tool_response_start: require_special_token(&tokenizer, "<|tool_response>")?,
            tool_response_end: require_special_token(&tokenizer, "<tool_response|>")?,
            quote: require_special_token(&tokenizer, QUOTE)?,
            image_start: require_special_token(&tokenizer, "<|image>")?,
            image_placeholder: require_special_token(&tokenizer, "<|image|>")?,
            image_end: require_special_token(&tokenizer, "<image|>")?,
            video_placeholder: require_special_token(&tokenizer, "<|video|>")?,
            audio_start: require_special_token(&tokenizer, "<|audio>")?,
            audio_placeholder: require_special_token(&tokenizer, "<|audio|>")?,
            audio_end: require_special_token(&tokenizer, "<audio|>")?,
        };
        let stop_tokens = [special_tokens.sequence_end, special_tokens.turn_end, special_tokens.tool_response_start];
        Ok(Self { tokenizer, template, preserve_reasoning: false, special_tokens, stop_tokens })
    }

    /// Returns this renderer with `preserve_reasoning`, which determines whether the reasoning of tool calls before the
    /// last user message is rendered, like the `preserve_thinking` option of the chat template. When it is `false`, as
    /// by default, that reasoning is dropped.
    #[inline]
    pub fn with_preserve_reasoning(mut self, preserve_reasoning: bool) -> Self {
        self.preserve_reasoning = preserve_reasoning;
        self
    }

    /// Returns the tokenizer used for prompt fragments and sampled text.
    #[inline]
    pub fn tokenizer(&self) -> &T {
        &self.tokenizer
    }

    /// Returns the chat template of this renderer.
    #[inline]
    pub fn template(&self) -> GemmaTemplate {
        self.template
    }

    /// Returns whether the renderer keeps the reasoning of tool calls before the last user message.
    #[inline]
    pub fn preserve_reasoning(&self) -> bool {
        self.preserve_reasoning
    }

    /// Appends the turns of `conversation` to `rendering`, followed by the generation prefix if `prompt` is `true`.
    /// A prompt cannot follow sampled tokens that end the conversation or that end without a stop token.
    fn render_turns(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        conversation: &Conversation,
        prompt: bool,
    ) -> Result<(), RendererError> {
        let special_tokens = &self.special_tokens;
        let thinking = match conversation.reasoning_effort() {
            None => false,
            Some(ReasoningEffort::Named(name)) if name == "none" => false,
            Some(ReasoningEffort::Named(name)) if name == "enabled" => true,
            Some(ReasoningEffort::Named(_) | ReasoningEffort::Value(_)) => {
                return Err(RendererError::InvalidConversation {
                    message: "the Gemma 4 reasoning effort must be `none` or `enabled`".to_string(),
                });
            }
        };

        let messages = conversation.messages();
        conversation.validate()?;

        rendering.push_tokens(&[special_tokens.sequence_start])?;

        let mut index = 0;
        let system = messages.first().filter(|message| matches!(message.role(), Role::System | Role::Developer));
        if thinking || system.is_some() || !conversation.tools().is_empty() {
            rendering.begin_turn();
            rendering.push_tokens(&[special_tokens.turn_start])?;
            rendering.push_text("system\n", None);

            if thinking {
                rendering.begin_region(Region::Setting);
                rendering.push_tokens(&[special_tokens.think])?;
                rendering.end_region();
                rendering.push_text("\n", None);
            }

            if let Some(system) = system {
                rendering.add_message(index);
                self.render_content(rendering, system, index)?;
                index += 1;
            }

            for (tool_index, declaration) in conversation.tools().iter().enumerate() {
                let tool = declaration.function("Gemma 4")?;
                rendering.begin_region(Region::ToolDeclaration { tool: tool_index });
                rendering.push_tokens(&[special_tokens.tool_start])?;

                let name = tool.name();
                validate_name(name)?;
                let mut text = format!("declaration:{name}{{description:");
                write_quoted(tool.description(), &mut text)?;

                let parameters = tool.parameters();
                if parameters.is_truthy() {
                    if let Some(key) = parameters.duplicate_key() {
                        return Err(RendererError::InvalidConversation {
                            message: format!("duplicate property `{key}` in the schema of `{name}`"),
                        });
                    }
                    text.push_str(",parameters:");
                    write_schema(parameters, true, &mut text)?;
                }

                if let Some(schema) = tool.return_schema() {
                    // The template closes the response block only for object types.
                    let kind = schema.get("type");
                    if !matches!(kind, Some(JsonValue::String(kind)) if kind.eq_ignore_ascii_case("object")) {
                        return Err(RendererError::InvalidConversation {
                            message: format!("the Gemma 4 return schema of `{name}` must declare an object"),
                        });
                    }

                    text.push_str(",response:{");

                    if let Some(description) = schema.get("description").filter(|value| value.is_truthy()) {
                        let JsonValue::String(description) = description else {
                            return Err(RendererError::InvalidConversation {
                                message: format!("the Gemma 4 return description of `{name}` must be a string"),
                            });
                        };

                        text.push_str("description:");
                        write_quoted(description, &mut text)?;
                        text.push(',');
                    }

                    text.push_str("type:");
                    write_quoted("OBJECT", &mut text)?;
                    text.push('}');
                }

                text.push('}');

                self.render_payload(rendering, &text, None)?;
                rendering.push_tokens(&[special_tokens.tool_end])?;
                rendering.end_region();
            }

            self.render_turn_end(rendering)?;
        }

        // A tool call, its results and the model continuation share a single turn header.
        let last_user = messages.iter().rposition(|message| message.role() == Role::User);
        let mut state = TurnState::Closed;

        // The template output is encoded as a whole, so a fragment stays open until a special token or a change of
        // supervision follows it, which lets merges cross message boundaries. A model header is not supervised, so it
        // is encoded alone, which also lets it end the prompt before sampling.
        while let Some(message) = messages.get(index) {
            if state == TurnState::Ended {
                return Err(RendererError::InvalidConversation {
                    message: format!(
                        "the `{}` message at index {} follows sampled tokens that end the conversation with `<eos>`",
                        message.role(),
                        index,
                    ),
                });
            }

            if message.is_response() && state == TurnState::Unfinished {
                return Err(RendererError::InvalidConversation {
                    message: format!(
                        "the response in the `assistant` message at index {index} follows sampled tokens that do not \
                        end with a stop token",
                    ),
                });
            }

            match message.role() {
                Role::User => {
                    rendering.begin_turn();
                    rendering.push_tokens(&[special_tokens.turn_start])?;
                    rendering.push_text("user\n", None);
                    rendering.add_message(index);
                    self.render_content(rendering, message, index)?;
                    self.render_turn_end(rendering)?;
                    (index, state) = (index + 1, TurnState::Closed);
                }
                Role::Assistant => {
                    // A response starts at the end of the prompt for the preceding messages.
                    let mut channel_open = false;
                    if message.is_response() {
                        channel_open = self.render_generation_prefix(rendering, state, thinking)?;
                    } else if matches!(state, TurnState::Closed | TurnState::Unfinished) {
                        rendering.begin_turn();
                        rendering.push_tokens(&[special_tokens.turn_start])?;
                        rendering.push_text("model\n", None);
                    }

                    (index, state) = if let Some(response_tokens) = message.response_tokens() {
                        self.render_response_tokens(rendering, messages, index, response_tokens, channel_open)?
                    } else {
                        self.render_assistant_message(rendering, messages, index, last_user, thinking, channel_open)?
                    };
                }
                Role::System | Role::Developer | Role::Tool => {
                    return Err(RendererError::InvalidConversation {
                        message: format!("unexpected `{}` turn at index {}", message.role(), index),
                    });
                }
            }
        }

        if prompt {
            if state == TurnState::Ended {
                return Err(RendererError::InvalidConversation {
                    message: "a prompt cannot follow sampled tokens that end the conversation".to_string(),
                });
            }

            if state == TurnState::Unfinished {
                return Err(RendererError::InvalidConversation {
                    message: "a prompt cannot follow sampled tokens that do not end with a stop token".to_string(),
                });
            }

            if state != TurnState::Incomplete {
                rendering.begin_region(Region::GenerationPrefix);
                self.render_generation_prefix(rendering, state, thinking)?;
                rendering.end_region();
            }
        }

        Ok(())
    }

    /// Renders the parts of the assistant message at `index`, which has no sampled tokens, and its tool results,
    /// returning the index of the next message and the state of the turn.
    ///
    /// # Parameters
    ///
    ///   - `rendering`: Conversation under construction, which already has the header of the turn.
    ///   - `messages`: Messages of the conversation.
    ///   - `index`: Index of the assistant message.
    ///   - `last_user`: Index of the last user message, if any. The template keeps reasoning after that message.
    ///   - `thinking`: Whether the conversation enables thinking.
    ///   - `channel_open`: Whether the generation prefix opened the thought channel.
    fn render_assistant_message(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        messages: &[Message],
        index: usize,
        last_user: Option<usize>,
        thinking: bool,
        channel_open: bool,
    ) -> Result<(usize, TurnState), RendererError> {
        let special_tokens = &self.special_tokens;
        let message = &messages[index];

        // Validate the original order before rendering calls ahead of the message's content.
        let mut reasoning = None;
        let mut has_calls = false;
        let mut has_prior_content = false;
        for (part_index, part) in message.parts().iter().enumerate() {
            match part {
                MessagePart::Content(_) => has_prior_content = true,
                MessagePart::Commentary(_) => {
                    return Err(RendererError::InvalidConversation {
                        message: "the Gemma 4 format has no commentary".to_string(),
                    });
                }
                MessagePart::Reasoning(text) if text.is_empty() && message.open_part() != Some(part_index) => {
                    // Empty reasoning renders nothing unless the model continues it.
                }
                MessagePart::Reasoning(_) if part_index > 0 => {
                    return Err(RendererError::InvalidConversation {
                        message: "the Gemma 4 format has no reasoning after another part of the same message"
                            .to_string(),
                    });
                }
                MessagePart::Reasoning(_) if !message.is_complete() && !thinking => {
                    return Err(RendererError::InvalidConversation {
                        message: "reasoning in an incomplete Gemma 4 message requires the reasoning effort `enabled`"
                            .to_string(),
                    });
                }
                MessagePart::Reasoning(text) => reasoning = Some(text),
                MessagePart::ToolCall(_) if !message.is_complete() && has_prior_content => {
                    return Err(RendererError::InvalidConversation {
                        message: "a tool call cannot follow text in an incomplete Gemma 4 message, because the format \
                                  writes the text after the calls"
                            .to_string(),
                    });
                }
                MessagePart::ToolCall(_) => has_calls = true,
                MessagePart::ToolResult(_) => {}
            }
        }

        rendering.add_message(index);
        rendering.set_supervised(true)?;

        let is_open = message.open_part() == Some(0);
        let keeps_reasoning = last_user.is_none_or(|last| index > last) || (self.preserve_reasoning && has_calls);
        if let Some(reasoning) = reasoning.filter(|_| is_open || keeps_reasoning) {
            rendering.begin_region(Region::Part { message: index, part: 0 });
            if !channel_open {
                rendering.push_tokens(&[special_tokens.channel_start])?;
                rendering.push_text("thought\n", None);
            }

            rendering.push_text(reasoning, Some(index));

            if !is_open {
                rendering.push_text("\n", None);
                rendering.push_tokens(&[special_tokens.channel_end])?;
            }

            rendering.end_region();
        } else if channel_open {
            rendering.push_tokens(&[special_tokens.channel_end])?;
        }

        for (part_index, part) in message.parts().iter().enumerate() {
            let MessagePart::ToolCall(call) = part else { continue };

            // Earlier text can still be open. Encode it first, so that its errors precede those of the call.
            rendering.end_fragment()?;
            validate_name(call.name())?;
            rendering.begin_region(Region::Part { message: index, part: part_index });
            rendering.push_tokens(&[special_tokens.tool_call_start])?;

            let mut arguments = String::new();
            write_argument(call.arguments(), false, &mut arguments)?;
            rendering.push_text("call:", None);
            rendering.push_text(call.name(), Some(index));
            self.render_payload(rendering, &arguments, Some(index))?;
            rendering.push_tokens(&[special_tokens.tool_call_end])?;
            rendering.end_region();
        }

        let next = if has_calls { self.render_tool_results(rendering, messages, index)? } else { index + 1 };
        let has_results = next > index + 1;
        rendering.set_supervised(true)?;
        let has_content = self.render_content(rendering, message, index)?;

        // Consecutive assistant messages share a turn, and the open text of this one can merge with that of the next
        // one. A response to a prompt instead requires the exact prefix of a prompt ending here, so ignore it when
        // deciding whether to close the current turn.
        let next_role = messages.get(next).filter(|next| !next.is_response()).map(Message::role);
        let state = if !message.is_complete() {
            TurnState::Incomplete
        } else if has_calls && !has_results {
            rendering.push_tokens(&[special_tokens.tool_response_start])?;
            TurnState::ToolCall
        } else if next_role == Some(Role::Assistant) {
            return Ok((next, TurnState::Continuing));
        } else {
            if !has_results || has_content || next_role.is_some() {
                self.render_turn_end(rendering)?;
            }

            // The release selects the generation prefix from the last block type even if assistant text after the tool
            // results closed the turn.
            if has_results { TurnState::ToolResponse } else { TurnState::Closed }
        };

        rendering.set_supervised(false)?;

        Ok((next, state))
    }

    /// Replays `response_tokens` for the assistant message at `index` and renders its tool results. Returns the index
    /// of the next message and the state of the turn. `channel_open` is whether the generation prefix opened the
    /// thought channel.
    fn render_response_tokens(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        messages: &[Message],
        index: usize,
        response_tokens: &ResponseTokens,
        channel_open: bool,
    ) -> Result<(usize, TurnState), RendererError> {
        let special_tokens = &self.special_tokens;
        let is_complete = messages[index].is_complete();
        rendering.add_message(index);
        let stop = rendering.push_response_tokens(response_tokens, &self.stop_tokens, index, is_complete)?;
        let next = index + 1;

        if stop == Some(special_tokens.sequence_end) {
            return Ok((next, TurnState::Ended));
        }

        if stop == Some(special_tokens.turn_end) {
            self.render_turn_separator(rendering)?;
            return Ok((next, TurnState::Closed));
        }

        if stop == Some(special_tokens.tool_response_start) {
            let after_results = self.render_tool_results(rendering, messages, index)?;
            if after_results == next {
                return Ok((next, TurnState::ToolCall));
            }

            // A user turn after the results ends the turn that the sampled response left open.
            if messages.get(after_results).is_some_and(|message| message.role() == Role::User) {
                self.render_turn_end(rendering)?;
            }

            return Ok((after_results, TurnState::ToolResponse));
        }

        // Before a later message, close any unfinished thought and the turn with unsupervised context.
        if next < messages.len() {
            let channel = [special_tokens.channel_start, special_tokens.channel_end];
            let channel_open = match response_tokens.tokens().iter().rev().find(|token| channel.contains(token)) {
                Some(token) => *token == special_tokens.channel_start,
                None => channel_open,
            };

            if channel_open {
                rendering.push_tokens(&[special_tokens.channel_end])?;
            }

            self.render_turn_end(rendering)?;
        }

        Ok((next, if is_complete { TurnState::Unfinished } else { TurnState::Incomplete }))
    }

    /// Ends the open turn with its delimiter and separates it from the next one.
    fn render_turn_end(&self, rendering: &mut RenderedConversationBuilder<'_, T>) -> Result<(), RendererError> {
        rendering.push_tokens(&[self.special_tokens.turn_end])?;
        self.render_turn_separator(rendering)
    }

    /// Ends the open turn and appends the line break that separates it from the next one. The line break belongs to
    /// neither turn, is not supervised and is encoded alone.
    fn render_turn_separator(&self, rendering: &mut RenderedConversationBuilder<'_, T>) -> Result<(), RendererError> {
        rendering.end_turn();
        rendering.set_supervised(false)?;
        rendering.push_text("\n", None);
        rendering.end_fragment()
    }

    /// Appends the generation prefix for `state` and returns whether it opens the thought channel. The model samples
    /// the text after the prefix, so the prefix is encoded alone.
    fn render_generation_prefix(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        state: TurnState,
        thinking: bool,
    ) -> Result<bool, RendererError> {
        let special_tokens = &self.special_tokens;
        if state == TurnState::Closed {
            rendering.begin_turn();
            rendering.push_tokens(&[special_tokens.turn_start])?;
            rendering.push_text("model\n", None);

            if !thinking && !matches!(self.template, GemmaTemplate::V4E2B | GemmaTemplate::V4E4B) {
                rendering.push_tokens(&[special_tokens.channel_start])?;
                rendering.push_text("thought\n", None);
                rendering.push_tokens(&[special_tokens.channel_end])?;
            }

            return Ok(false);
        }

        // Without a new header, the response belongs to the last turn, even if text after tool results ended it.
        rendering.resume_turn();
        if state == TurnState::ToolResponse && thinking {
            // The model continues the turn after tool results, so the template opens only its thought channel.
            rendering.push_tokens(&[special_tokens.channel_start])?;
            rendering.push_text("thought\n", None);

            return Ok(true);
        }

        Ok(false)
    }

    /// Appends the content of `message`, whose index is `index`, to `rendering`. Adjacent text is encoded together so
    /// that merges can cross content part and message boundaries. The text after the last media part stays in the open
    /// fragment, which the caller can extend. Returns whether `message` has any content, since the template treats text
    /// that is empty after trimming and removing channels as no content.
    fn render_content(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        message: &Message,
        index: usize,
    ) -> Result<bool, RendererError> {
        let special_tokens = &self.special_tokens;
        let mut has_content = false;
        for (part_index, part) in message.parts().iter().enumerate() {
            let MessagePart::Content(content) = part else { continue };
            let region = Region::Part { message: index, part: part_index };
            match content {
                ContentPart::Text(value) => {
                    let mut value = Cow::Borrowed(value.as_str());
                    if message.role() == Role::Assistant
                        && (value.contains("<|channel>") || value.contains("<channel|>"))
                    {
                        // Authored text can include an embedded thought channel. Only the visible text is supervised.
                        let visible = value.split("<channel|>").map(|part| part.split("<|channel>").next().unwrap());
                        value = Cow::Owned(visible.collect());
                    }

                    let text = value.trim();
                    rendering.push_part(text, index, part_index);
                    has_content |= !text.is_empty();

                    // System text in a list gets a trailing space even if the list has only one part.
                    if matches!(message.role(), Role::System | Role::Developer) && message.string_content().is_none() {
                        rendering.push_text(" ", None);
                    }

                    continue;
                }
                ContentPart::Image { .. } | ContentPart::Audio { .. } | ContentPart::Video { .. }
                    if message.role() != Role::User =>
                {
                    return Err(RendererError::InvalidConversation {
                        message: "only user turns allow Gemma 4 media".to_string(),
                    });
                }
                ContentPart::Image { token_count } => {
                    rendering.begin_region(region);
                    rendering.push_tokens(&[special_tokens.image_start])?;
                    rendering.push_media(MediaKind::Image, special_tokens.image_placeholder, *token_count, index)?;
                    rendering.push_tokens(&[special_tokens.image_end])?;
                    rendering.end_region();
                }
                ContentPart::ImageGrid { .. } => {
                    return Err(RendererError::InvalidConversation {
                        message: "the Gemma 4 format has no image grids".to_string(),
                    });
                }
                ContentPart::Audio { token_count } => {
                    if matches!(self.template, GemmaTemplate::V4_26BA4B | GemmaTemplate::V4_31B) {
                        return Err(RendererError::InvalidConversation {
                            message: "the Gemma 4 31B and 26B-A4B models do not accept audio".to_string(),
                        });
                    }

                    rendering.begin_region(region);
                    rendering.push_tokens(&[special_tokens.audio_start])?;
                    rendering.push_media(MediaKind::Audio, special_tokens.audio_placeholder, *token_count, index)?;
                    rendering.push_tokens(&[special_tokens.audio_end])?;
                    rendering.end_region();
                }
                ContentPart::Video { frames } => {
                    if frames.is_empty() || !frames.is_sorted_by_key(|frame| frame.timestamp()) {
                        return Err(RendererError::InvalidConversation {
                            message: "video timestamps must be non-empty and in presentation order".to_string(),
                        });
                    }

                    rendering.begin_region(region);
                    for (position, frame) in frames.iter().enumerate() {
                        let separator = if position == 0 { "" } else { " " };
                        let timestamp = frame.timestamp().as_secs_f64();
                        let minutes = (timestamp / 60.0).floor();
                        let seconds = (timestamp % 60.0) as u8;
                        rendering.push_text(&format!("{separator}{minutes:02.0}:{seconds:02} "), None);
                        rendering.push_tokens(&[special_tokens.image_start])?;
                        rendering.push_media(
                            MediaKind::Video,
                            special_tokens.video_placeholder,
                            frame.token_count(),
                            index,
                        )?;

                        rendering.push_tokens(&[special_tokens.image_end])?;
                    }

                    rendering.end_region();
                }
            }

            has_content = true;
        }

        Ok(has_content)
    }

    /// Appends a tool payload to `rendering`, interpreting only format-controlled quotation marks as special tokens.
    /// `message` is the index of the message that supplied the payload, or [`None`] for a tool declaration.
    fn render_payload(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        payload: &str,
        message: Option<usize>,
    ) -> Result<(), RendererError> {
        for (index, text) in payload.split(QUOTE).enumerate() {
            if index != 0 {
                rendering.push_tokens(&[self.special_tokens.quote])?;
            }
            rendering.push_text(text, message);
        }
        Ok(())
    }

    /// Renders the results in the consecutive tool messages after the assistant message at `index` and returns the
    /// index after these messages.
    fn render_tool_results(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        messages: &[Message],
        index: usize,
    ) -> Result<usize, RendererError> {
        let start = index + 1;
        let count = messages[start..].iter().take_while(|message| message.role() == Role::Tool).count();
        if count == 0 {
            return Ok(start);
        }

        // Each result with the indices of its message and part, which form its region.
        let end = start + count;
        let results = (start..end)
            .flat_map(|message| {
                messages[message].tool_results().enumerate().map(move |(part, result)| (message, part, result))
            })
            .collect::<Vec<_>>();

        // Parsed calls have no identifiers. Positions are reliable only when all results are anonymous and ordered.
        let calls = messages[index].tool_calls().collect::<Vec<_>>();
        let sampled = messages[index].response_tokens().is_some();
        let positional = sampled
            && results.len() == calls.len()
            && results
                .iter()
                .all(|(_, _, result)| result.name().is_none_or(str::is_empty) && result.call_id().is_none());

        let mut names = None;
        for (position, &(result_index, part, result)) in results.iter().enumerate() {
            let name = result.name().filter(|name| !name.is_empty());
            let id = result.call_id();

            // The name of the function comes from the message with the call or from the result itself.
            let (function, source) = if positional {
                (calls[position].name(), Some(index))
            } else if !sampled && let [call] = calls.as_slice() {
                // The template falls back to the supplied name if the single call's identifier differs.
                if call.id() == id {
                    (call.name(), Some(index))
                } else {
                    name.map_or(("unknown", None), |name| (name, Some(result_index)))
                }
            } else if sampled && let Some(name) = name {
                // An explicit name permits replay even when the sampled response could not be parsed.
                (name, Some(result_index))
            } else {
                // Build the index only when a result uses an identifier. Duplicate identifiers are ambiguous,
                // and removing a match prevents two results from claiming the same call.
                let names = names.get_or_insert_with(|| {
                    let mut by_id = HashMap::new();
                    for call in &calls {
                        if let Some(id) = call.id() {
                            by_id.entry(id).and_modify(|name| *name = None).or_insert(Some(call.name()));
                        }
                    }
                    by_id
                });

                let function = id.and_then(|id| names.remove(id)).flatten();
                let function = function.ok_or_else(|| RendererError::InvalidConversation {
                    message: format!(
                        "a tool result in the message at index {result_index} does not identify a unique call",
                    ),
                })?;

                (function, Some(index))
            };

            if part == 0 {
                rendering.add_message(result_index);
            }

            rendering.begin_region(Region::Part { message: result_index, part });

            // Sampling stops at the first marker. Only authored calls still need that marker, and later markers belong
            // to the observations.
            if !sampled || position != 0 {
                rendering.push_tokens(&[self.special_tokens.tool_response_start])?;
            }

            rendering.set_supervised(false)?;
            self.render_named_response(rendering, function, source, result, result_index)?;
            rendering.end_region();
        }

        Ok(end)
    }

    /// Appends `result`, the result of a call of the function `name`, to `rendering`.
    ///
    /// # Parameters
    ///
    ///   - `rendering`: Conversation under construction.
    ///   - `name`: Name of the function.
    ///   - `source`: Index of the message that supplied `name`, or [`None`] if the format generated it.
    ///   - `result`: Result of the call.
    ///   - `index`: Index of the message that contains `result`.
    fn render_named_response(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        name: &str,
        source: Option<usize>,
        result: &ToolResult,
        index: usize,
    ) -> Result<(), RendererError> {
        validate_name(name)?;

        if result.is_error() {
            return Err(RendererError::InvalidConversation {
                message: "the Gemma 4 format has no failed tool results".to_string(),
            });
        }

        // The text parts of a result form a single string.
        let mut payload = String::new();
        match result.output() {
            ToolOutput::Content(content) => {
                let mut text = String::new();
                for part in content {
                    let ContentPart::Text(value) = part else {
                        return Err(RendererError::InvalidConversation {
                            message: "the Gemma 4 renderer accepts only text and JSON in tool results".to_string(),
                        });
                    };

                    text.push_str(value);
                }

                write_quoted(&text, &mut payload)?;
            }
            ToolOutput::Json(value) => {
                if let Some(key) = value.duplicate_key() {
                    return Err(RendererError::InvalidConversation {
                        message: format!("the result of a call of `{name}` contains the repeated key `{key}`"),
                    });
                }

                write_argument(value, false, &mut payload)?;
            }
        }

        rendering.push_text("response:", None);
        rendering.push_text(name, source);

        if matches!(result.output(), ToolOutput::Json(JsonValue::Object(_))) {
            self.render_payload(rendering, &payload, Some(index))?;
        } else {
            rendering.push_text("{value:", None);
            self.render_payload(rendering, &payload, Some(index))?;
            rendering.push_text("}", None);
        }

        rendering.push_tokens(&[self.special_tokens.tool_response_end])
    }
}

impl<T: Tokenizer> Renderer for GemmaRenderer<T> {
    #[inline]
    fn maximum_sequence_length(&self) -> usize {
        self.template.maximum_sequence_length()
    }

    impl_render_methods!();

    #[inline]
    fn stop_tokens(&self) -> &[TokenId] {
        &self.stop_tokens
    }

    fn parse_with_regions(&self, tokens: &[TokenId]) -> Result<(Message, Annotations<Tokens, Region>), RendererError> {
        // Without a prompt, only a lone channel end identifies a response starting inside a thought.
        let in_thought = !tokens.starts_with(&[self.special_tokens.channel_start])
            && tokens.contains(&self.special_tokens.channel_end);
        ResponseParser::new(&self.tokenizer, GemmaResponseFormat::new(in_thought), &[])?.parse(tokens)
    }

    fn response_parser(&self, prompt: &RenderedConversation) -> Result<ResponseParser<'_>, RendererError> {
        // The generation prefix leaves the thought channel open if nothing follows the token that opens it.
        let continued_tokens = prompt.continued_tokens(&self.stop_tokens);
        let prefix = &prompt.tokens()[..prompt.tokens().len() - continued_tokens.len()];
        let last_marker = prefix.iter().rev().find(|&&token| self.tokenizer.is_special_token(token));
        let format = GemmaResponseFormat::new(last_marker == Some(&self.special_tokens.channel_start));
        ResponseParser::new(&self.tokenizer, format, continued_tokens)
    }
}

/// A lexical piece of the Gemma 4 tool grammar. A consumer can distinguish a constructor such as `Inner{x:1}` from an
/// object by inspecting the word before the opening brace.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GemmaToolCallPiece<'o> {
    /// The initial `call:`.
    Prefix,

    /// Function name between `call:` and the first opening brace, before validation.
    Name(&'o str),

    /// An unquoted word, preserving the spelling of numbers and qualified names.
    Word(&'o str),

    /// Whitespace outside a quoted string.
    Whitespace(&'o str),

    /// One of `{`, `}`, `[`, `]`, `:` and `,`.
    Delimiter(char),

    /// Opening `<|"|>`.
    StringStart,

    /// Literal content between two quotes. Braces and separators here have no structural meaning.
    StringContent(&'o str),

    /// Closing `<|"|>`.
    StringEnd,
}

/// Reads one Gemma 4 tool call, leaving the interpretation of argument values to the caller.
///
/// Use [`GemmaResponseFormat`] for ordinary calls. A format that allows additional expressions can feed this reader
/// the [pieces](ResponsePiece) between `<|tool_call>` and `<tool_call|>`. Recognize `<|"|>` as a marker, including
/// inside a string. In text, treat other apparent markers inside a string as literal text. Each callback receives its
/// original byte range starting at the `c` of `call:`. Only an unconfirmed name or word spans multiple pieces.
#[derive(Clone, Debug, Default)]
pub struct GemmaToolCall {
    /// Number of bytes consumed, including the prefix and quotes.
    position: usize,

    /// Whether the opening brace has established the name of the function.
    arguments: bool,

    /// Whether the last quote opened a string.
    in_string: bool,

    /// Name or word that can still grow in the next fragment.
    pending: String,
}

impl GemmaToolCall {
    /// Creates a reader at the start of `call:`.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns whether the reader is inside a quoted string.
    #[inline]
    pub fn in_string(&self) -> bool {
        self.in_string
    }

    /// Returns the unfinished function name or word. The partial `call:` prefix is never part of this text.
    #[inline]
    pub fn pending(&self) -> &str {
        &self.pending
    }

    /// Reads the next piece of a call and emits each complete word, delimiter and available string fragment.
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::MalformedResponse`] for a wrong prefix, a quote before the arguments or an unexpected
    /// control marker. The consumer validates names, nesting and values according to the grammar it supports.
    pub fn push(
        &mut self,
        piece: ResponsePiece<'_>,
        mut emit: impl FnMut(GemmaToolCallPiece<'_>, Range<usize>),
    ) -> Result<(), RendererError> {
        const PREFIX: &str = "call:";

        let mut text = match piece {
            ResponsePiece::Marker(QUOTE) if self.arguments => {
                self.end_word(&mut emit);
                self.in_string = !self.in_string;
                let quote =
                    if self.in_string { GemmaToolCallPiece::StringStart } else { GemmaToolCallPiece::StringEnd };
                emit(quote, self.position..self.position + QUOTE.len());
                self.position += QUOTE.len();
                return Ok(());
            }
            ResponsePiece::Marker(delimiter @ ("{" | "}" | "[" | "]" | ":" | ",")) | ResponsePiece::Text(delimiter) => {
                delimiter
            }
            ResponsePiece::Marker(_) => {
                return Err(RendererError::MalformedResponse {
                    message: format!("unexpected control token at position {}", self.position),
                });
            }
        };

        if self.position < PREFIX.len() {
            let remaining = &PREFIX[self.position..];
            let length = remaining.len().min(text.len());
            if text.as_bytes()[..length] != remaining.as_bytes()[..length] {
                return Err(RendererError::MalformedResponse {
                    message: "the tool call does not start with `call:`".to_string(),
                });
            }

            self.position += length;
            if self.position < PREFIX.len() {
                return Ok(());
            }

            emit(GemmaToolCallPiece::Prefix, 0..PREFIX.len());
            text = &text[length..];
        }

        if !self.arguments {
            let length = text.find('{').unwrap_or(text.len());
            self.pending.push_str(&text[..length]);
            self.position += length;

            if length == text.len() {
                return Ok(());
            }

            emit(GemmaToolCallPiece::Name(&self.pending), PREFIX.len()..self.position);
            self.pending.clear();
            self.arguments = true;
            text = &text[length..];
        }

        while !text.is_empty() {
            let length = match text.as_bytes()[0] {
                _ if self.in_string => {
                    emit(GemmaToolCallPiece::StringContent(text), self.position..self.position + text.len());
                    text.len()
                }
                byte @ (b'{' | b'}' | b'[' | b']' | b':' | b',') => {
                    self.end_word(&mut emit);
                    emit(GemmaToolCallPiece::Delimiter(char::from(byte)), self.position..self.position + 1);
                    1
                }
                b' ' | b'\n' | b'\r' | b'\t' => {
                    self.end_word(&mut emit);
                    let length = text.len() - text.trim_start_matches([' ', '\n', '\r', '\t']).len();
                    emit(GemmaToolCallPiece::Whitespace(&text[..length]), self.position..self.position + length);
                    length
                }
                _ => {
                    let length = text.find(['{', '}', '[', ']', ':', ',', ' ', '\n', '\r', '\t']).unwrap_or(text.len());
                    self.pending.push_str(&text[..length]);
                    length
                }
            };

            text = &text[length..];
            self.position += length;
        }

        Ok(())
    }

    /// Flushes a final bare word. The consumer checks closing delimiters and the structure of the arguments.
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::MalformedResponse`] if the call has no opening brace or ends inside a string.
    pub fn finish(&mut self, mut emit: impl FnMut(GemmaToolCallPiece<'_>, Range<usize>)) -> Result<(), RendererError> {
        if !self.arguments {
            return Err(RendererError::MalformedResponse {
                message: "the tool call ends before its arguments".to_string(),
            });
        }

        if self.in_string {
            return Err(RendererError::MalformedResponse { message: "the tool call ends inside a string".to_string() });
        }

        self.end_word(&mut emit);

        Ok(())
    }

    /// A delimiter or the end of the call establishes the exact spelling of an unquoted word.
    fn end_word(&mut self, emit: &mut impl FnMut(GemmaToolCallPiece<'_>, Range<usize>)) {
        if !self.pending.is_empty() {
            let start = self.position - self.pending.len();
            emit(GemmaToolCallPiece::Word(&self.pending), start..self.position);
            self.pending.clear();
        }
    }
}

/// [`ResponseFormat`] of Gemma 4.
///
/// A response can start with the thought channel `<|channel>thought\n{reasoning}\n<channel|>`, which the prompt may
/// already have opened. Text and tool calls follow in any order. A call is `<|tool_call>call:{name}{{arguments}}` up to
/// `<tool_call|>`, where the arguments are an object with unquoted keys and `<|"|>` around each string.
#[derive(Clone, Debug, Default)]
pub struct GemmaResponseFormat {
    /// Part of the response that comes next.
    state: GemmaResponseState,
}

impl GemmaResponseFormat {
    /// Creates a [`GemmaResponseFormat`]. `in_thought` is whether the generation prefix of the prompt opens the
    /// thought channel, which it does after tool results if thinking is enabled.
    #[inline]
    pub fn new(in_thought: bool) -> Self {
        let state =
            if in_thought { GemmaResponseState::Thought { pending_newline: None } } else { GemmaResponseState::Start };
        Self { state }
    }
}

impl ResponseFormat for GemmaResponseFormat {
    fn markers(&self) -> &[&str] {
        if let GemmaResponseState::Call(call) = &self.state
            && call.syntax.in_string()
        {
            return &[QUOTE];
        }
        &["<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>", QUOTE, "<eos>", "<turn|>", "<|tool_response>"]
    }

    fn process(
        &mut self,
        piece: ResponsePiece<'_>,
        range: Range<usize>,
        writer: &mut ResponseWriter,
    ) -> Result<(), RendererError> {
        match (&mut self.state, piece) {
            (_, ResponsePiece::Marker("<eos>" | "<turn|>" | "<|tool_response>")) => {
                self.finish(range.start, writer)?;
                writer.end_response();
            }
            (GemmaResponseState::Start, ResponsePiece::Marker("<|channel>")) => {
                self.state = GemmaResponseState::ChannelName { length: 0 }
            }
            (GemmaResponseState::ChannelName { length }, ResponsePiece::Text(text)) => {
                let expected = &"thought\n"[*length..];
                if let Some(thought) = text.strip_prefix(expected) {
                    self.state = GemmaResponseState::Thought { pending_newline: None };
                    if !thought.is_empty() {
                        return self.process(ResponsePiece::Text(thought), range, writer);
                    }
                } else if expected.starts_with(text) {
                    *length += text.len();
                } else {
                    return Err(RendererError::MalformedResponse {
                        message: "the thought channel at position 0 does not start with `thought` and a newline"
                            .to_string(),
                    });
                }
            }
            (GemmaResponseState::Thought { pending_newline }, ResponsePiece::Text(text)) => {
                // The channel can only be at the start of the response. An empty one is not a part.
                if writer.open_part().is_none() {
                    writer.start_part(ResponsePartKind::Reasoning, 0);
                }

                // The last newline before `<channel|>` belongs to the format, so hold it back until more text follows.
                if let Some(position) = pending_newline.take() {
                    writer.push_text_from("\n", position..position + 1);
                }

                // The channel name can end in the same piece as the first words of the thought.
                let start = writer.bytes().end - text.len();
                let thought = text.strip_suffix('\n').unwrap_or(text);
                let end = start + thought.len();
                *pending_newline = (thought.len() < text.len()).then_some(end);
                writer.push_text_from(thought, start..end);
            }
            (GemmaResponseState::Thought { .. }, ResponsePiece::Marker("<channel|>")) => {
                writer.end_part(range.end);
                self.state = GemmaResponseState::Content;
            }
            (GemmaResponseState::Start | GemmaResponseState::Content, ResponsePiece::Text(text)) => {
                if writer.open_part().is_none() {
                    writer.start_part(ResponsePartKind::Text, range.start);
                }
                writer.push_text(text);
                self.state = GemmaResponseState::Content;
            }
            (GemmaResponseState::Start | GemmaResponseState::Content, ResponsePiece::Marker("<|tool_call>")) => {
                writer.end_part(range.start);
                writer.start_part(ResponsePartKind::ToolCall, range.start);
                self.state = GemmaResponseState::Call(Box::new(GemmaCall::new(writer.bytes().end)));
            }
            (GemmaResponseState::Call(call), ResponsePiece::Text(_)) if !writer.is_partial_marker() => {
                call.push(piece, writer)?
            }
            (GemmaResponseState::Call(_), ResponsePiece::Text(_)) => {}
            (GemmaResponseState::Call(call), ResponsePiece::Marker(QUOTE)) if call.syntax.arguments => {
                call.push(piece, writer)?
            }
            (GemmaResponseState::Call(call), ResponsePiece::Marker("<tool_call|>")) if call.syntax.arguments => {
                call.finish(writer)?;
                writer.end_part(range.end);
                self.state = GemmaResponseState::Content;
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
        match &mut self.state {
            GemmaResponseState::Start | GemmaResponseState::Content => writer.end_part(position),
            GemmaResponseState::ChannelName { .. } | GemmaResponseState::Thought { .. } => {
                // Without `<channel|>`, the last newline belongs to the reasoning.
                if let GemmaResponseState::Thought { pending_newline: Some(start) } = self.state {
                    writer.push_text_from("\n", start..start + 1);
                }

                return Err(RendererError::MalformedResponse {
                    message: "the thought channel at position 0 ends without `<channel|>`".to_string(),
                });
            }
            GemmaResponseState::Call(call)
                if writer.is_interrupted() && !call.syntax.arguments && !call.syntax.pending().is_empty() =>
            {
                let end = call.start + call.syntax.position;
                let name = take(&mut call.syntax.pending);
                let source = end - name.len()..end;
                writer.interrupt_tool_call(name, source);
            }
            GemmaResponseState::Call(_) => {
                let start = writer.part_start();
                return Err(RendererError::MalformedResponse {
                    message: format!("the tool call at position {start} ends without `<tool_call|>`"),
                });
            }
        }
        Ok(())
    }
}

/// How the last message affects the next turn or generation prefix.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum TurnState {
    /// The next assistant message needs a model header.
    Closed,

    /// Another authored assistant message continues the same text.
    Continuing,

    /// A call awaits its results.
    ToolCall,

    /// The last assistant message has calls with results.
    ToolResponse,

    /// The last message is incomplete, so the model continues it.
    Incomplete,

    /// Sampling stopped without a stop token.
    Unfinished,

    /// The model produced `<eos>`.
    Ended,
}

/// Identifiers of the special tokens of the Gemma 4 format.
#[derive(Copy, Clone, Debug)]
struct GemmaSpecialTokens {
    /// Start of sequence, `<bos>`.
    sequence_start: TokenId,

    /// End of sequence, `<eos>`.
    sequence_end: TokenId,

    /// Start of turn, `<|turn>`.
    turn_start: TokenId,

    /// End of turn, `<turn|>`.
    turn_end: TokenId,

    /// Thinking instruction, `<|think|>`.
    think: TokenId,

    /// Start of thought channel, `<|channel>`.
    channel_start: TokenId,

    /// End of thought channel, `<channel|>`.
    channel_end: TokenId,

    /// Start of tool declaration, `<|tool>`.
    tool_start: TokenId,

    /// End of tool declaration, `<tool|>`.
    tool_end: TokenId,

    /// Start of tool call, `<|tool_call>`.
    tool_call_start: TokenId,

    /// End of tool call, `<tool_call|>`.
    tool_call_end: TokenId,

    /// Start of tool response, `<|tool_response>`.
    tool_response_start: TokenId,

    /// End of tool response, `<tool_response|>`.
    tool_response_end: TokenId,

    /// Delimiter of string arguments, `<|"|>`.
    quote: TokenId,

    /// Start of image, `<|image>`, which also opens each video frame.
    image_start: TokenId,

    /// Image placeholder, `<|image|>`.
    image_placeholder: TokenId,

    /// End of image, `<image|>`, which also closes each video frame.
    image_end: TokenId,

    /// Video frame placeholder, `<|video|>`.
    video_placeholder: TokenId,

    /// Start of audio clip, `<|audio>`.
    audio_start: TokenId,

    /// Audio placeholder, `<|audio|>`.
    audio_placeholder: TokenId,

    /// End of audio clip, `<audio|>`.
    audio_end: TokenId,
}

/// State of a [`GemmaResponseFormat`].
#[derive(Clone, Debug, Default)]
enum GemmaResponseState {
    /// Start of the response, where a thought channel can open.
    #[default]
    Start,

    /// Name of the thought channel.
    ChannelName {
        /// Number of bytes of `thought\n` so far.
        length: usize,
    },

    /// Reasoning before `<channel|>`.
    Thought {
        /// Byte position of the trailing newline, if any, that is not in the output yet.
        pending_newline: Option<usize>,
    },

    /// Text, or the start of a tool call, after the thought channel.
    Content,

    /// Call after its opening marker.
    Call(Box<GemmaCall>),
}

/// The native lexical reader and the JSON argument grammar used by the renderer.
#[derive(Clone, Debug)]
struct GemmaCall {
    /// Reader for the name, separators and quote markers.
    syntax: GemmaToolCall,

    /// Standard argument object, without native expression extensions.
    arguments: GemmaArguments,

    /// First byte of `call:` in the response.
    start: usize,

    /// Byte of the opening brace in the response, established when the reader emits the name.
    arguments_start: usize,
}

impl GemmaCall {
    /// Starts a tool call at byte position `start`, immediately after its opening marker.
    fn new(start: usize) -> Self {
        Self { syntax: GemmaToolCall::new(), arguments: GemmaArguments::new(), start, arguments_start: start }
    }

    /// Emits the function name at the opening brace and streams the argument object thereafter.
    fn push(&mut self, piece: ResponsePiece<'_>, writer: &mut ResponseWriter) -> Result<(), RendererError> {
        // The scanner already separated quote markers, so each intervening piece is one literal fragment.
        if let ResponsePiece::Text(text) = piece
            && self.syntax.in_string()
        {
            self.syntax.position += text.len();
            if let Ok(reader) = &mut self.arguments.reader
                && reader.advance_string(text)
            {
                writer.push_tool_call_from(
                    ToolCallDelta::Value(ValueDelta::StringContent(text.to_string())),
                    writer.bytes(),
                );
            }

            return Ok(());
        }

        let position = writer.part_start();
        let mut result = Ok(());
        self.syntax
            .push(piece, |piece, bytes| {
                if result.is_err() {
                    return;
                }
                let source = self.start + bytes.start..self.start + bytes.end;
                match piece {
                    GemmaToolCallPiece::Prefix => {}
                    GemmaToolCallPiece::Name(name) => {
                        if validate_name(name).is_err() {
                            result = Err(RendererError::MalformedResponse {
                                message: format!("invalid function name in the tool call at position {position}"),
                            });
                            return;
                        }
                        self.arguments_start = source.end;
                        writer.push_tool_call_from(ToolCallDelta::Name(name.to_string()), source);
                    }
                    piece => result = self.arguments.push(piece, source, writer),
                }
            })
            .map_err(|_| RendererError::MalformedResponse {
                message: format!("the tool call at position {position} does not start with `call:`"),
            })?;

        result
    }

    /// Flushes the final word and checks the argument grammar before closing the call.
    fn finish(&mut self, writer: &mut ResponseWriter) -> Result<(), RendererError> {
        let position = writer.part_start();
        self.syntax
            .finish(|piece, _| {
                if let GemmaToolCallPiece::Word(word) = piece {
                    self.arguments.pending.push_str(word);
                }
            })
            .map_err(|_| RendererError::MalformedResponse {
                message: format!("the tool call at position {position} ends inside a string"),
            })?;

        let end = writer.bytes().start;
        self.arguments.delimiter(None, end..end, writer)?;

        let result = match &mut self.arguments.reader {
            Ok(reader) => reader.finish(|_, _| {}),
            Err(error) => Err(error.clone()),
        };
        result.map_err(|error| RendererError::MalformedResponse {
            message: format!("the arguments of the tool call at position {position} are not valid: {error}"),
        })?;

        writer.annotate_arguments(self.arguments_start..end, ArgumentSyntax::Native);

        Ok(())
    }
}

/// Gemma uses unquoted keys and literal strings. Feed the corresponding JSON syntax to [`JsonReader`] while keeping
/// each delta's source in the original response. No escaped copy of a string is needed.
#[derive(Clone, Debug)]
struct GemmaArguments {
    /// The first JSON error is reported when the call closes, after validating native names and quotes.
    reader: Result<JsonReader, JsonError>,

    /// Number of enclosing arrays and objects, including the argument object.
    depth: usize,

    /// Unquoted field before a delimiter, including whitespace. A colon identifies a key.
    pending: String,

    /// Whether the syntax since the last quote contains a bare double quote.
    bare_quote: bool,

    /// Whether the syntax since the last quote contains an invalid key.
    invalid_key: bool,
}

impl GemmaArguments {
    /// Starts reading the argument object at its opening brace.
    fn new() -> Self {
        Self {
            reader: Ok(JsonReader::new(false)),
            depth: 0,
            pending: String::new(),
            bare_quote: false,
            invalid_key: false,
        }
    }

    /// Processes a lexical piece of the argument object at `source` in the response.
    fn push(
        &mut self,
        piece: GemmaToolCallPiece<'_>,
        source: Range<usize>,
        writer: &mut ResponseWriter,
    ) -> Result<(), RendererError> {
        match piece {
            GemmaToolCallPiece::Prefix | GemmaToolCallPiece::Name(_) => unreachable!(),
            GemmaToolCallPiece::Word(text) | GemmaToolCallPiece::Whitespace(text) => self.pending.push_str(text),
            GemmaToolCallPiece::Delimiter(delimiter) => self.delimiter(Some(delimiter), source, writer)?,
            GemmaToolCallPiece::StringStart | GemmaToolCallPiece::StringEnd => {
                self.delimiter(Some('"'), source, writer)?;
            }
            GemmaToolCallPiece::StringContent(_) => unreachable!(),
        }
        Ok(())
    }

    /// A colon turns the preceding field into a quoted key. Other delimiters commit the field as a JSON value.
    /// Keep diagnostics at the format's original validation points, the next quote or the end marker.
    fn delimiter(
        &mut self,
        delimiter: Option<char>,
        source: Range<usize>,
        writer: &mut ResponseWriter,
    ) -> Result<(), RendererError> {
        let text = self.pending.trim();
        self.bare_quote |= text.contains('"');

        let key = delimiter == Some(':');
        self.invalid_key |= key && validate_name(text).is_err();

        if matches!(delimiter, None | Some('"')) {
            let start = writer.part_start();
            if self.bare_quote {
                return Err(RendererError::MalformedResponse {
                    message: format!("the tool call at position {start} has a string without `{QUOTE}`"),
                });
            }

            if self.invalid_key {
                return Err(RendererError::MalformedResponse {
                    message: format!("invalid argument name in the tool call at position {start}"),
                });
            }
        }

        if self.bare_quote || self.invalid_key || self.reader.is_err() {
            self.pending.clear();
            return Ok(());
        }

        let end = source.start - (self.pending.len() - self.pending.trim_end().len());
        let field = end - text.len()..end;
        let mut quoted = String::new();
        let syntax = if key {
            write_string(text, &mut quoted);
            &quoted
        } else {
            text
        };

        let mut emit = |delta, _: Range<usize>| {
            let bytes = match delta {
                ValueDelta::ObjectStart | ValueDelta::ArrayStart => {
                    self.depth += 1;
                    if self.depth == 1 {
                        return;
                    }
                    source.clone()
                }
                ValueDelta::ObjectEnd | ValueDelta::ArrayEnd => {
                    self.depth -= 1;
                    if self.depth == 0 {
                        return;
                    }
                    source.clone()
                }
                ValueDelta::StringStart | ValueDelta::StringEnd => source.clone(),
                ValueDelta::Key(_) if !key => return,
                ValueDelta::Null | ValueDelta::Boolean(_) | ValueDelta::Number(_) | ValueDelta::Key(_) => field.clone(),
                ValueDelta::Literal(_) | ValueDelta::StringContent(_) => return,
            };

            push_json_argument(writer, delta, bytes, self.depth);
        };

        let reader = self.reader.as_mut().unwrap();
        let result = reader.push(syntax, &mut emit).and_then(|()| {
            if let Some(delimiter) = delimiter {
                reader.push(delimiter.encode_utf8(&mut [0; 4]), emit)?;
            }
            Ok(())
        });

        if let Err(error) = result {
            self.reader = Err(error);
        }

        self.pending.clear();
        Ok(())
    }
}

/// Checks a function name or an unquoted object key before embedding it in the tool grammar.
fn validate_name(name: &str) -> Result<(), RendererError> {
    if name.is_empty() || name.contains(['{', '}', '[', ']', ',', ':', '"', '\\']) || name.trim() != name {
        return Err(RendererError::InvalidConversation {
            message: format!("invalid Gemma 4 tool name or key `{name}`"),
        });
    }
    Ok(())
}

/// Writes a schema into `text`. Only nested properties can have a description, choices, array items or nullability.
fn write_schema(value: &JsonValue, root: bool, text: &mut String) -> Result<(), RendererError> {
    let Some(JsonValue::String(kind)) = value.get("type") else {
        return Err(RendererError::InvalidConversation {
            message: "a Gemma 4 function schema requires a string `type`".to_string(),
        });
    };

    let kind = kind.to_uppercase();
    text.push('{');
    if !root {
        if let Some(JsonValue::String(description)) = value.get("description")
            && !description.is_empty()
        {
            text.push_str("description:");
            write_quoted(description, text)?;
            text.push(',');
        }

        if kind == "STRING"
            && let Some(choices @ JsonValue::Array(items)) = value.get("enum")
            && !items.is_empty()
        {
            text.push_str("enum:");
            write_argument(choices, true, text)?;
            text.push(',');
        }

        if kind == "ARRAY"
            && let Some(items @ JsonValue::Object(entries)) = value.get("items")
            && !entries.is_empty()
        {
            text.push_str("items:");
            write_array_items(items, text)?;
            text.push(',');
        }

        if matches!(value.get("nullable"), Some(JsonValue::Boolean(true))) {
            text.push_str("nullable:true,");
        }
    }

    if root || kind == "OBJECT" {
        if let Some(properties) = value.get("properties") {
            if !root || !matches!(properties, JsonValue::Object(entries) if entries.is_empty()) {
                write_properties(properties, false, text)?;
                text.push(',');
            }
        } else if !root {
            write_properties(value, true, text)?;
            text.push(',');
        }

        if let Some(required @ JsonValue::Array(items)) = value.get("required")
            && !items.is_empty()
        {
            text.push_str("required:");
            write_argument(required, true, text)?;
            text.push(',');
        }
    }

    text.push_str("type:");
    write_quoted(&kind, text)?;
    text.push('}');
    Ok(())
}

/// Writes the property map. Only a flattened object mixes schema metadata with the property names.
fn write_properties(properties: &JsonValue, flattened: bool, text: &mut String) -> Result<(), RendererError> {
    text.push_str("properties:{");
    let start = text.len();
    for (key, value) in sorted_entries(properties)? {
        if flattened && matches!(key.as_str(), "description" | "type" | "properties" | "required" | "nullable") {
            continue;
        }

        validate_name(key)?;

        if text.len() != start {
            text.push(',');
        }

        text.push_str(key);
        text.push(':');

        write_schema(value, false, text)?;
    }

    text.push('}');
    Ok(())
}

/// Writes an array element definition. The release template sorts these fields and uppercases type names.
fn write_array_items(items: &JsonValue, text: &mut String) -> Result<(), RendererError> {
    text.push('{');
    let start = text.len();
    for (key, value) in sorted_entries(items)? {
        if matches!(value, JsonValue::Null) {
            continue;
        }

        validate_name(key)?;
        if text.len() != start {
            text.push(',');
        }

        if key == "properties" {
            write_properties(value, false, text)?;
            continue;
        }

        text.push_str(key);
        text.push(':');

        if key != "type" {
            write_argument(value, true, text)?;
        } else if let JsonValue::String(name) = value {
            write_quoted(&name.to_uppercase(), text)?;
        } else if let JsonValue::Array(names) = value {
            text.push('[');
            for (index, name) in names.iter().enumerate() {
                let JsonValue::String(name) = name else {
                    return Err(RendererError::InvalidConversation {
                        message: "the Gemma 4 array element type names must be strings".to_string(),
                    });
                };

                if index > 0 {
                    text.push(',');
                }

                write_quoted(&name.to_uppercase(), text)?;
            }

            text.push(']');
        } else {
            return Err(RendererError::InvalidConversation {
                message: "the Gemma 4 array element type must be a string or an array of strings".to_string(),
            });
        }
    }

    text.push('}');
    Ok(())
}

/// Writes a value in Gemma's tool grammar. Keys in calls and results are bare, even in nested objects.
fn write_argument(value: &JsonValue, quote_keys: bool, text: &mut String) -> Result<(), RendererError> {
    match value {
        JsonValue::Null | JsonValue::Boolean(_) | JsonValue::Integer(_) | JsonValue::Float(_) => {
            value.write_json(JsonFormat::Compact, text)?;
        }
        JsonValue::String(value) => write_quoted(value, text)?,
        JsonValue::Array(items) => {
            text.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    text.push(',');
                }
                write_argument(item, quote_keys, text)?;
            }
            text.push(']');
        }
        JsonValue::Object(_) => {
            text.push('{');
            for (index, (key, value)) in sorted_entries(value)?.into_iter().enumerate() {
                if index > 0 {
                    text.push(',');
                }

                if quote_keys {
                    write_quoted(key, text)?;
                } else {
                    validate_name(key)?;
                    text.push_str(key);
                }

                text.push(':');
                write_argument(value, quote_keys, text)?;
            }

            text.push('}');
        }
    }

    Ok(())
}

/// Writes a quoted tool string, which cannot contain the delimiter because the template has no escape for it.
fn write_quoted(value: &str, text: &mut String) -> Result<(), RendererError> {
    if value.contains(QUOTE) {
        return Err(RendererError::InvalidConversation {
            message: format!("a Gemma 4 tool string cannot contain `{QUOTE}`"),
        });
    }

    text.push_str(QUOTE);
    text.push_str(value);
    text.push_str(QUOTE);
    Ok(())
}

/// Returns entries in the case-insensitive order of Jinja's `dictsort` filter.
fn sorted_entries(value: &JsonValue) -> Result<Vec<&(String, JsonValue)>, RendererError> {
    let JsonValue::Object(entries) = value else {
        return Err(RendererError::InvalidConversation {
            message: "expected an object in a Gemma 4 function declaration".to_string(),
        });
    };

    let mut entries = entries.iter().collect::<Vec<_>>();
    entries.sort_by_cached_key(|(key, _)| key.to_lowercase());
    Ok(entries)
}

#[cfg(test)]
mod tests {
    use std::env::var;
    use std::path::Path;
    use std::slice::from_ref;
    use std::time::Duration;

    use indoc::indoc;
    use pretty_assertions::assert_eq;
    use serde_json::json;

    use crate::renderers::conversations::{Tool, ToolCall, ToolNamespace, Turn, VideoFrame, VideoTimestamp};
    use crate::renderers::responses::{ResponseDelta, ResponseEnd, ResponseTextParser, ToolCallArguments};
    use crate::renderers::tests::{
        CheckedRenderer, TestTokenizer, assert_continued, assert_labels, assert_origins, assert_parsed_regions,
        assert_response_regions, assert_resumed, assert_sampled_response, assert_streamed, final_message, rendered,
        supervised_tokens, tokens,
    };
    use crate::{HuggingFaceTokenizer, Projection, StreamingProcessor};

    use super::*;

    /// Special tokens of the format, in the order of their identifiers in the tokenizers of these tests.
    const SPECIAL_TOKENS: [&str; 21] = [
        "<bos>",
        "<eos>",
        "<turn|>",
        "<|tool_response>",
        "<|turn>",
        "<|think|>",
        "<|channel>",
        "<channel|>",
        "<|tool>",
        "<tool|>",
        "<|tool_call>",
        "<tool_call|>",
        "<tool_response|>",
        QUOTE,
        "<|image>",
        "<|image|>",
        "<image|>",
        "<|video|>",
        "<|audio>",
        "<|audio|>",
        "<audio|>",
    ];

    /// Returns a renderer with one token per ordinary byte and separate control tokens.
    fn renderer(template: GemmaTemplate) -> CheckedRenderer<GemmaRenderer<TestTokenizer>> {
        CheckedRenderer(GemmaRenderer::new(TestTokenizer::new(&SPECIAL_TOKENS), template).unwrap())
    }

    /// Loads the 31B-IT tokenizer shared by the release parity tests.
    fn release_renderer() -> CheckedRenderer<GemmaRenderer<HuggingFaceTokenizer>> {
        let directory = var("RYFT_GEMMA_4_RELEASE_DIRECTORY").unwrap();
        let tokenizer = HuggingFaceTokenizer::from_file(Path::new(&directory).join("tokenizer.json")).unwrap();
        let renderer = GemmaRenderer::new(tokenizer, GemmaTemplate::V4_31B).unwrap();
        assert_eq!(renderer.stop_tokens(), &[1, 106, 50]);
        CheckedRenderer(renderer)
    }

    /// A single system part followed by a schema with explicit and flattened object properties.
    fn schema_conversation() -> Conversation {
        let parameters = JsonValue::parse(indoc! {r#"
            {
                "type":"object",
                "properties":{
                    "type":{"type":"object","properties":{"description":{"type":"string"}}},
                    "items":{"type":"array","items":{"type":"object","properties":{"required":{"type":"integer"}}}},
                    "nullable":{"type":"object","nullable":true,"n":{"type":"integer"}},
                    "properties":{"type":"array","items":{"type":["integer","null"]}}
                },
                "required":["type"]
            }
        "#})
        .unwrap();
        let system = Message::new(Role::System).with_content_part(ContentPart::Text(" Hi ".to_string()));
        Conversation::new(vec![system]).with_tool(Tool::new("f").with_parameters(parameters))
    }

    /// Constructs a tool interaction with reasoning, a response identified by call identifier and a continuation.
    fn tool_conversation() -> Conversation {
        let parameters = JsonValue::parse(indoc! {r#"
            {
                "type":"object",
                "properties":{
                    "days":{"type":"integer"},
                    "city":{"type":"string","description":"City","enum":["Paris","Tokyo"]}
                },
                "required":["city"]
            }
        "#})
        .unwrap();
        let tool = Tool::new("weather").with_description("Weather?").with_parameters(parameters);
        let arguments = JsonValue::parse(r#"{"days":2,"city":"Paris"}"#).unwrap();
        let call = ToolCall::new("weather", arguments).unwrap().with_id("f");
        Conversation::new(vec![
            Message::text(Role::User, " Paris? "),
            Message::new(Role::Assistant).with_reasoning("Find it.").with_text("").with_tool_call(call),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("Sunny!").with_call_id("f")),
            Message::text(Role::Assistant, " Done. "),
        ])
        .with_tool(tool)
        .with_reasoning_effort(ReasoningEffort::Named("enabled".to_string()))
    }

    #[test]
    fn test_gemma_template_maximum_sequence_length() {
        assert_eq!(GemmaTemplate::V4E2B.maximum_sequence_length(), 131_072);
        assert_eq!(GemmaTemplate::V4E4B.maximum_sequence_length(), 131_072);
        assert_eq!(GemmaTemplate::V4_12BUnified.maximum_sequence_length(), 262_144);
        assert_eq!(GemmaTemplate::V4_26BA4B.maximum_sequence_length(), 262_144);
        assert_eq!(GemmaTemplate::V4_31B.maximum_sequence_length(), 262_144);
    }

    #[test]
    fn test_gemma_renderer_new() {
        let renderer = GemmaRenderer::new(TestTokenizer::new(&SPECIAL_TOKENS), GemmaTemplate::V4E2B).unwrap();
        assert_eq!(renderer.tokenizer().token_id("<audio|>"), Some(276));

        assert!(matches!(
            GemmaRenderer::new(TestTokenizer::new(&["<bos>"]), GemmaTemplate::V4E2B),
            Err(RendererError::MissingSpecialToken { token }) if token == "<eos>",
        ));
    }

    #[test]
    fn test_gemma_renderer_with_preserve_reasoning() {
        let renderer = CheckedRenderer(renderer(GemmaTemplate::V4E2B).0.with_preserve_reasoning(true));
        let mut history = tool_conversation().messages().to_vec();
        history[3] = Message::new(Role::Assistant).with_reasoning("Answer.").with_text("Done.");
        history.push(Message::text(Role::User, "Tomorrow?"));

        // Only the reasoning of tool calls survives a later user message.
        assert_eq!(
            renderer.render(&Conversation::new(history)),
            rendered(
                renderer.tokenizer(),
                &[
                    ("<bos><|turn>user\nParis?<turn|>\n<|turn>model\n", false),
                    (
                        "<|channel>thought\nFind it.\n<channel|><|tool_call>call:weather{city:<|\"|>Paris<|\"|>,\
                        days:2}<tool_call|><|tool_response>",
                        true,
                    ),
                    ("response:weather{value:<|\"|>Sunny!<|\"|>}<tool_response|>", false),
                    ("Done.<turn|>", true),
                    ("\n<|turn>user\nTomorrow?<turn|>\n", false),
                ],
                Vec::new(),
            ),
        );
    }

    #[test]
    fn test_gemma_renderer_tokenizer() {
        assert_eq!(renderer(GemmaTemplate::V4_31B).tokenizer().token_id("<bos>"), Some(256));
    }

    #[test]
    fn test_gemma_renderer_template() {
        assert_eq!(renderer(GemmaTemplate::V4_12BUnified).template(), GemmaTemplate::V4_12BUnified);
    }

    #[test]
    fn test_gemma_renderer_preserve_reasoning() {
        let renderer = renderer(GemmaTemplate::V4E2B);
        assert!(!renderer.preserve_reasoning());
        assert!(renderer.0.with_preserve_reasoning(true).preserve_reasoning());
    }

    #[test]
    fn test_gemma_renderer_maximum_sequence_length() {
        for template in [GemmaTemplate::V4E4B, GemmaTemplate::V4_31B] {
            assert_eq!(renderer(template).maximum_sequence_length(), template.maximum_sequence_length());
        }
    }

    #[test]
    fn test_gemma_renderer_render() {
        let renderer = renderer(GemmaTemplate::V4_12BUnified);
        let conversation = Conversation::new(vec![
            Message::text(Role::System, " Be brief. "),
            Message::text(Role::User, " <turn|> "),
            Message::text(Role::Assistant, "<|channel>thought\nPrivate<channel|> Visible."),
        ]);
        let rendered_conversation = renderer.render(&conversation);

        // A literal turn marker inside user content is a sequence of ordinary bytes. The model output and its stop
        // token are the 9 supervised tokens before the final newline.
        let mut expected_tokens = tokens(renderer.tokenizer(), "<bos><|turn>system\nBe brief.<turn|>\n<|turn>user\n");
        expected_tokens.extend("<turn|>".bytes().map(TokenId::from));
        expected_tokens.extend(tokens(renderer.tokenizer(), "<turn|>\n<|turn>model\nVisible.<turn|>\n"));
        let mut expected_supervision = vec![false; expected_tokens.len()];
        expected_supervision[expected_tokens.len() - 10..expected_tokens.len() - 1].fill(true);
        assert_eq!(rendered_conversation, RenderedConversation::new(expected_tokens, expected_supervision));

        let sampled = supervised_tokens(rendered_conversation.as_ref().unwrap());
        assert_eq!(renderer.parse(&sampled), Ok(Message::text(Role::Assistant, "Visible.")));

        // Developer instructions join the system turn. A scalar has no trailing space.
        let conversation = Conversation::new(vec![Message::text(Role::Developer, " Be brief. ")]);
        assert_eq!(
            renderer.render(&conversation),
            rendered(renderer.tokenizer(), &[("<bos><|turn>system\nBe brief.<turn|>\n", false)], Vec::new()),
        );

        // Each part of system content with several parts is followed by a space.
        let system = Message::text(Role::System, " Be ").with_content_part(ContentPart::Text("brief. ".to_string()));
        assert_eq!(
            renderer.render(&Conversation::new(vec![system])),
            rendered(renderer.tokenizer(), &[("<bos><|turn>system\nBe brief. <turn|>\n", false)], Vec::new()),
        );
    }

    #[allow(clippy::single_range_in_vec_init)]
    #[test]
    fn test_gemma_renderer_render_consecutive_assistant_messages() {
        // Consecutive assistant messages continue one turn, which only the last of them ends. Their text is encoded
        // together, so a byte level tokenizer with the merge of `A` and `B` produces a single token for it.
        let added_tokens = (14..)
            .zip(SPECIAL_TOKENS)
            .map(|(id, token)| json!({"content": token, "id": id, "special": true}))
            .collect::<Vec<_>>();
        let definition = json!({
            "added_tokens": added_tokens,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
            "decoder": {"type": "ByteLevel"},
            "model": {
                "type": "BPE",
                "vocab": {
                    "A": 0, "B": 1, "AB": 2, "d": 3, "e": 4, "H": 5, "i": 6, "l": 7, "m": 8, "o": 9, "r": 10, "s": 11,
                    "u": 12, "Ċ": 13,
                },
                "merges": [["A", "B"]],
            },
        });
        let tokenizer = HuggingFaceTokenizer::from_json(&definition.to_string()).unwrap();
        let renderer = GemmaRenderer::new(tokenizer, GemmaTemplate::V4_12BUnified).unwrap();
        let conversation = Conversation::new(vec![
            Message::text(Role::User, "Hi"),
            Message::text(Role::Assistant, "A"),
            Message::text(Role::Assistant, "B"),
        ]);
        assert_eq!(
            renderer.render(&conversation),
            rendered(
                renderer.tokenizer(),
                &[("<bos><|turn>user\nHi<turn|>\n<|turn>model\n", false), ("AB<turn|>", true), ("\n", false)],
                Vec::new(),
            ),
        );

        // Both messages contribute to the shared token, which belongs to the content of both.
        let aligned = renderer.render_with_alignment(&conversation).unwrap();
        let (conversation, alignment) = aligned.into_parts();
        assert_eq!(alignment.sources(&[18..19]), Ok(vec![1..3]));
        assert_eq!(alignment.targets(&[1..2], Projection::Overlapping), Ok(vec![18..19]));
        assert_eq!(alignment.targets(&[2..3], Projection::Overlapping), Ok(vec![18..19]));
        assert_eq!(alignment.targets(&[2..3], Projection::Contained), Ok(vec![]));
        assert_eq!(alignment.targets(&[1..3], Projection::Contained), Ok(vec![18..19]));
        assert_labels(
            renderer.tokenizer(),
            conversation.rendered(),
            conversation.regions(),
            &[
                ("Hi", Region::Part { message: 0, part: 0 }),
                ("AB", Region::Part { message: 1, part: 0 }),
                ("AB", Region::Part { message: 2, part: 0 }),
            ],
        );

        // The model samples the shared token and the delimiter of the turn but not its header.
        let turn = conversation.turns().spans_at(19).unwrap().next().unwrap();
        assert_eq!(turn, &(11..20, Turn::new(1, vec![1, 2])));
        let supervision = &conversation.rendered().supervision()[turn.0.clone()];
        assert_eq!(supervision, &[false, false, false, false, false, false, false, true, true]);
    }

    #[test]
    fn test_gemma_renderer_render_tools() {
        let renderer = renderer(GemmaTemplate::V4_26BA4B);
        let conversation = tool_conversation();
        assert_eq!(
            renderer.render(&conversation),
            rendered(
                renderer.tokenizer(),
                &[
                    (
                        "<bos><|turn>system\n<|think|>\n<|tool>declaration:weather{description:<|\"|>Weather?<|\"|>,\
                        parameters:{properties:{city:{description:<|\"|>City<|\"|>,enum:[<|\"|>Paris<|\"|>,\
                        <|\"|>Tokyo<|\"|>],type:<|\"|>STRING<|\"|>},days:{type:<|\"|>INTEGER<|\"|>}},\
                        required:[<|\"|>city<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|><turn|>\n\
                        <|turn>user\nParis?<turn|>\n<|turn>model\n",
                        false,
                    ),
                    (
                        "<|channel>thought\nFind it.\n<channel|><|tool_call>call:weather{city:<|\"|>Paris<|\"|>,\
                        days:2}<tool_call|><|tool_response>",
                        true,
                    ),
                    ("response:weather{value:<|\"|>Sunny!<|\"|>}<tool_response|>", false),
                    ("Done.<turn|>", true),
                    ("\n", false),
                ],
                Vec::new(),
            ),
        );

        // A tool observation continues the same turn with no additional model header.
        let with_result = Conversation::new(conversation.messages()[..3].to_vec());
        assert_eq!(
            renderer.render_prompt(&with_result),
            rendered(
                renderer.tokenizer(),
                &[
                    ("<bos><|turn>user\nParis?<turn|>\n<|turn>model\n", false),
                    (
                        "<|channel>thought\nFind it.\n<channel|><|tool_call>call:weather{city:<|\"|>Paris<|\"|>,\
                        days:2}<tool_call|><|tool_response>",
                        true,
                    ),
                    ("response:weather{value:<|\"|>Sunny!<|\"|>}<tool_response|>", false),
                ],
                Vec::new(),
            ),
        );

        // Results without content end the turn before a later user message. A `null` argument is spelled as in JSON,
        // and a result that matches no call identifier and has an empty author name is attributed to `unknown`.
        let call = ToolCall::new("weather", JsonValue::parse(r#"{"city":null}"#).unwrap()).unwrap().with_id("g");
        let conversation = Conversation::new(vec![
            Message::text(Role::User, "Paris?"),
            Message::new(Role::Assistant).with_tool_call(call),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("Sunny!").with_name("")),
            Message::text(Role::User, "Thanks."),
        ]);
        assert_eq!(
            renderer.render(&conversation),
            rendered(
                renderer.tokenizer(),
                &[
                    ("<bos><|turn>user\nParis?<turn|>\n<|turn>model\n", false),
                    ("<|tool_call>call:weather{city:null}<tool_call|><|tool_response>", true),
                    ("response:unknown{value:<|\"|>Sunny!<|\"|>}<tool_response|>", false),
                    ("<turn|>", true),
                    ("\n<|turn>user\nThanks.<turn|>\n", false),
                ],
                Vec::new(),
            ),
        );
    }

    #[test]
    fn test_gemma_renderer_render_tool_schemas() {
        // The release preserves the trailing space of a one-part list and filters schema keys only in the flattened
        // object. The explicit property maps use all five names that would otherwise be filtered.
        let renderer = renderer(GemmaTemplate::V4_31B);
        let expected = "<bos><|turn>system\nHi <|tool>declaration:f{description:<|\"|><|\"|>,parameters:{properties:{\
                        items:{items:{properties:{required:{type:<|\"|>INTEGER<|\"|>}},type:<|\"|>OBJECT<|\"|>},\
                        type:<|\"|>ARRAY<|\"|>},nullable:{nullable:true,properties:{n:{type:<|\"|>INTEGER<|\"|>}},\
                        type:<|\"|>OBJECT<|\"|>},properties:{items:{type:[<|\"|>INTEGER<|\"|>,<|\"|>NULL<|\"|>]},\
                        type:<|\"|>ARRAY<|\"|>},type:{properties:{description:{type:<|\"|>STRING<|\"|>}},\
                        type:<|\"|>OBJECT<|\"|>}},required:[<|\"|>type<|\"|>],type:<|\"|>OBJECT<|\"|>}}\
                        <tool|><turn|>\n";
        assert_eq!(
            renderer.render(&schema_conversation()),
            rendered(renderer.tokenizer(), &[(expected, false)], Vec::new()),
        );
    }

    #[test]
    fn test_gemma_renderer_render_return_schema() {
        let renderer = renderer(GemmaTemplate::V4_31B);
        let schema = JsonValue::parse(r#"{"type":"Object","properties":{"x":{"type":"number"}}}"#).unwrap();
        let tool = Tool::new("f").with_return_schema(schema).with_defer_loading(true);
        let conversation = Conversation::default().with_tool(tool);

        // The template declares deferred functions but drops the properties of the return schema.
        let declaration = r#"<|tool>declaration:f{description:<|"|><|"|>,response:{type:<|"|>OBJECT<|"|>}}<tool|>"#;
        let aligned = renderer.render_with_alignment(&conversation).unwrap();
        assert_labels(
            renderer.tokenizer(),
            aligned.output().rendered(),
            aligned.output().regions(),
            &[(declaration, Region::ToolDeclaration { tool: 0 })],
        );
    }

    #[test]
    fn test_gemma_renderer_render_parallel_tools() {
        let renderer = renderer(GemmaTemplate::V4E4B);
        let first = ToolCall::new("weather", JsonValue::Object(Vec::new())).unwrap();
        let second = ToolCall::new("time", JsonValue::Object(Vec::new())).unwrap();
        let calls = Message::new(Role::Assistant)
            .with_tool_call(first.clone().with_id("a"))
            .with_tool_call(second.clone().with_id("b"));
        let conversation = Conversation::new(vec![
            calls,
            Message::new(Role::Tool).with_tool_result(ToolResult::new("Noon").with_call_id("b")),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("Sunny").with_call_id("a")),
        ]);
        assert_eq!(
            renderer.render(&conversation),
            rendered(
                renderer.tokenizer(),
                &[
                    ("<bos><|turn>model\n", false),
                    ("<|tool_call>call:weather{}<tool_call|><|tool_call>call:time{}<tool_call|><|tool_response>", true),
                    (
                        "response:time{value:<|\"|>Noon<|\"|>}<tool_response|>\
                        <|tool_response>response:weather{value:<|\"|>Sunny<|\"|>}<tool_response|>",
                        false,
                    ),
                ],
                Vec::new(),
            ),
        );

        // Two absent identifiers must not associate both observations with the last function.
        let ambiguous = Conversation::new(vec![
            Message::new(Role::Assistant).with_tool_call(first).with_tool_call(second),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("Sunny").with_name("weather")),
        ]);
        assert!(matches!(
            renderer.render(&ambiguous),
            Err(RendererError::InvalidConversation { message })
                if message == "a tool result in the message at index 1 does not identify a unique call",
        ));
    }

    #[test]
    fn test_gemma_renderer_render_tool_results() {
        let renderer = renderer(GemmaTemplate::V4E2B);
        let value = JsonValue::parse(r#"{"b":[1.5,"x"],"a":{"c":null}}"#).unwrap();
        let first = ToolResult::new(value).with_call_id("a");
        let second = ToolResult::new(JsonValue::Boolean(true)).with_call_id("b");
        let calls = Message::new(Role::Assistant)
            .with_tool_call(ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap().with_id("a"))
            .with_tool_call(ToolCall::new("g", JsonValue::Object(Vec::new())).unwrap().with_id("b"));

        // An object supplies the entries of the response, and every other value is the entry `value`.
        let separate = Conversation::new(vec![
            calls.clone(),
            Message::new(Role::Tool).with_tool_result(first.clone()),
            Message::new(Role::Tool).with_tool_result(second.clone()),
        ]);
        let expected = rendered(
            renderer.tokenizer(),
            &[
                ("<bos><|turn>model\n", false),
                ("<|tool_call>call:f{}<tool_call|><|tool_call>call:g{}<tool_call|><|tool_response>", true),
                ("response:f{a:{c:null},b:[1.5,<|\"|>x<|\"|>]}<tool_response|>", false),
                ("<|tool_response>response:g{value:true}<tool_response|>", false),
            ],
            Vec::new(),
        );
        assert_eq!(renderer.render(&separate), expected);

        // One message can hold both results.
        let combined = Message::new(Role::Tool).with_tool_result(first).with_tool_result(second);
        assert_eq!(renderer.render(&Conversation::new(vec![calls, combined])), expected);

        // The template does not name the function if the identifier of its only call does not match.
        let call = ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap().with_id("a");
        let conversation = Conversation::new(vec![
            Message::new(Role::Assistant).with_tool_call(call),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("1")),
        ]);
        assert_eq!(
            renderer.render(&conversation),
            rendered(
                renderer.tokenizer(),
                &[
                    ("<bos><|turn>model\n", false),
                    ("<|tool_call>call:f{}<tool_call|><|tool_response>", true),
                    ("response:unknown{value:<|\"|>1<|\"|>}<tool_response|>", false),
                ],
                Vec::new(),
            ),
        );
    }

    #[test]
    fn test_gemma_renderer_render_part_order() {
        let renderer = renderer(GemmaTemplate::V4E2B);
        let first = ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap().with_id("f");
        let second = ToolCall::new("g", JsonValue::Object(Vec::new())).unwrap().with_id("g");
        let conversation = Conversation::new(vec![
            Message::new(Role::Assistant)
                .with_reasoning("Hm")
                .with_text("A")
                .with_tool_call(first)
                .with_text("B")
                .with_tool_call(second)
                .with_reasoning(""),
            Message::new(Role::Tool)
                .with_tool_result(ToolResult::new("1").with_call_id("f"))
                .with_tool_result(ToolResult::new("2").with_call_id("g")),
        ]);

        // The template writes all text after the results, and the regions still refer to the parts of the message.
        // Empty reasoning renders nothing, so it can follow other parts.
        let (conversation, _) = renderer.render_with_alignment(&conversation).unwrap().into_parts();
        assert_labels(
            renderer.tokenizer(),
            conversation.rendered(),
            conversation.regions(),
            &[
                ("<|channel>thought\nHm\n<channel|>", Region::Part { message: 0, part: 0 }),
                ("<|tool_call>call:f{}<tool_call|>", Region::Part { message: 0, part: 2 }),
                ("<|tool_call>call:g{}<tool_call|>", Region::Part { message: 0, part: 4 }),
                (
                    "<|tool_response>response:f{value:<|\"|>1<|\"|>}<tool_response|>",
                    Region::Part { message: 1, part: 0 },
                ),
                (
                    "<|tool_response>response:g{value:<|\"|>2<|\"|>}<tool_response|>",
                    Region::Part { message: 1, part: 1 },
                ),
                ("A", Region::Part { message: 0, part: 1 }),
                ("B", Region::Part { message: 0, part: 3 }),
            ],
        );
    }

    #[test]
    fn test_gemma_renderer_render_thought_history() {
        let renderer = renderer(GemmaTemplate::V4E2B);
        let mut history = tool_conversation().messages().to_vec();
        history.push(Message::text(Role::User, "Tomorrow?"));
        let conversation = Conversation::new(history).with_reasoning_effort(ReasoningEffort::Named("enabled".into()));

        // The reasoning of tool calls before the last user message is dropped.
        assert_eq!(
            renderer.render(&conversation),
            rendered(
                renderer.tokenizer(),
                &[
                    ("<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nParis?<turn|>\n<|turn>model\n", false),
                    ("<|tool_call>call:weather{city:<|\"|>Paris<|\"|>,days:2}<tool_call|><|tool_response>", true),
                    ("response:weather{value:<|\"|>Sunny!<|\"|>}<tool_response|>", false),
                    ("Done.<turn|>", true),
                    ("\n<|turn>user\nTomorrow?<turn|>\n", false),
                ],
                Vec::new(),
            ),
        );

        // The reasoning of every assistant message after the last user message is retained, with or without calls.
        let conversation = Conversation::new(vec![
            Message::text(Role::User, "Hi"),
            Message::new(Role::Assistant).with_reasoning("R").with_text("A"),
        ]);
        assert_eq!(
            renderer.render(&conversation),
            rendered(
                renderer.tokenizer(),
                &[
                    ("<bos><|turn>user\nHi<turn|>\n<|turn>model\n", false),
                    ("<|channel>thought\nR\n<channel|>A<turn|>", true),
                    ("\n", false),
                ],
                Vec::new(),
            ),
        );

        // Neither dropped reasoning nor an embedded thought channel has tokens that come from the message.
        let conversation = Conversation::new(vec![
            Message::new(Role::Assistant).with_reasoning("R").with_text("A<|channel>thought\nR\n<channel|>B"),
            Message::text(Role::User, "C"),
        ]);
        let aligned = renderer.render_with_alignment(&conversation).unwrap();
        assert_origins(
            renderer.tokenizer(),
            &aligned,
            &[
                ("<bos><|turn>model\n", &[]),
                ("AB", &[0]),
                ("<turn|>\n<|turn>user\n", &[]),
                ("C", &[1]),
                ("<turn|>\n", &[]),
            ],
        );
        assert_labels(
            renderer.tokenizer(),
            aligned.output().rendered(),
            aligned.output().regions(),
            &[("AB", Region::Part { message: 0, part: 1 }), ("C", Region::Part { message: 1, part: 0 })],
        );
    }

    #[test]
    fn test_gemma_renderer_render_sampled_tokens() {
        let renderer = renderer(GemmaTemplate::V4_31B);
        let tokenizer = renderer.tokenizer();

        // The sampled arguments include a space that the renderer would omit.
        let conversation = Conversation::new(vec![Message::text(Role::User, "Paris?")])
            .with_reasoning_effort(ReasoningEffort::Named("enabled".to_string()));
        let prompt = renderer.render_prompt(&conversation).unwrap();
        let call_text = "<|channel>thought\nFind it.\n<channel|><|tool_call>call:weather{city:<|\"|>Paris<|\"|>, \
                         days:2}<tool_call|><|tool_response>";
        let call = tokens(tokenizer, call_text);
        let arguments = JsonValue::parse(r#"{"city":"Paris","days":2}"#).unwrap();
        let call_message = Message::new(Role::Assistant)
            .with_reasoning("Find it.")
            .with_tool_call(ToolCall::new("weather", arguments).unwrap());
        assert_eq!(renderer.parse(&call), Ok(call_message.clone()));

        // The only result has neither a name nor an identifier, so its position gives the function. The next prompt
        // opens the thought channel, and the response that continues the turn starts inside it.
        let conversation = conversation
            .with_message(call_message.with_sampled_tokens(call.clone()))
            .with_message(Message::new(Role::Tool).with_tool_result(ToolResult::new("Sunny!")));
        let next_prompt = renderer.render_prompt(&conversation).unwrap();
        let answer_text = "Done.\n<channel|>It is sunny.<turn|>";
        let answer = tokens(tokenizer, answer_text);
        let answer_message = Message::new(Role::Assistant).with_reasoning("Done.").with_text("It is sunny.");
        let parser = renderer.response_parser(&next_prompt).unwrap();
        assert_eq!(parser.parse(&answer).unwrap().0, answer_message);

        // Each prompt extends the previous prompt and the response that the model sampled from it.
        let conversation = conversation.with_message(answer_message.with_sampled_tokens(answer.clone()));
        let rendered_conversation = renderer.render(&conversation).unwrap();
        let expected = rendered(
            tokenizer,
            &[
                ("<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nParis?<turn|>\n<|turn>model\n", false),
                (call_text, true),
                ("response:weather{value:<|\"|>Sunny!<|\"|>}<tool_response|><|channel>thought\n", false),
                (answer_text, true),
                ("\n", false),
            ],
            Vec::new(),
        )
        .unwrap();
        assert_eq!(rendered_conversation.tokens(), expected.tokens());
        assert_eq!(rendered_conversation.supervision(), expected.supervision());
        assert_eq!(rendered_conversation.sampled_spans().len(), 2);
        assert_sampled_response(&next_prompt, &prompt, &call, 0);
        assert_sampled_response(&rendered_conversation, &next_prompt, &answer, 1);
    }

    #[test]
    fn test_gemma_renderer_render_sampled_tokens_turn_boundaries() {
        let renderer = renderer(GemmaTemplate::V4_31B);
        let tokenizer = renderer.tokenizer();

        // With thinking disabled, the larger models sample after the empty thought channel of the prompt, and the
        // newline after a sampled end of turn is context.
        let conversation = Conversation::new(vec![
            Message::text(Role::User, "Hi"),
            Message::text(Role::Assistant, "Ignored").with_sampled_tokens(tokens(tokenizer, "Hello<turn|>")),
            Message::text(Role::User, "Bye"),
            Message::new(Role::Assistant).with_sampled_tokens(tokens(tokenizer, "Ciao<turn|>")),
        ]);
        let rendered_conversation = renderer.render(&conversation).unwrap();
        let expected = rendered(
            tokenizer,
            &[
                ("<bos><|turn>user\nHi<turn|>\n<|turn>model\n<|channel>thought\n<channel|>", false),
                ("Hello<turn|>", true),
                ("\n<|turn>user\nBye<turn|>\n<|turn>model\n<|channel>thought\n<channel|>", false),
                ("Ciao<turn|>", true),
                ("\n", false),
            ],
            Vec::new(),
        )
        .unwrap();
        assert_eq!(rendered_conversation.tokens(), expected.tokens());
        assert_eq!(rendered_conversation.supervision(), expected.supervision());

        // A response may be the first message and may also end the conversation.
        let conversation =
            Conversation::new(vec![Message::new(Role::Assistant).with_sampled_tokens(tokens(tokenizer, "Bye<eos>"))]);
        let rendered_conversation = renderer.render(&conversation).unwrap();
        let expected = rendered(
            tokenizer,
            &[("<bos><|turn>model\n<|channel>thought\n<channel|>", false), ("Bye<eos>", true)],
            Vec::new(),
        )
        .unwrap();
        assert_eq!(rendered_conversation.tokens(), expected.tokens());
        assert_eq!(rendered_conversation.supervision(), expected.supervision());
    }

    #[test]
    fn test_gemma_renderer_render_sampled_tokens_tool_results() {
        let renderer = renderer(GemmaTemplate::V4E2B);
        let tokenizer = renderer.tokenizer();
        let user = "<bos><|turn>user\nHi<turn|>\n<|turn>model\n";
        let calls_text = "<|tool_call>call:a{}<tool_call|><|tool_call>call:b{}<tool_call|><|tool_response>";
        let calls = tokens(tokenizer, calls_text);

        // Each call of a sampled response has one result, so the results without names are in the order of the calls.
        // The sampled response marker starts the first result, and the turn stays open for the continuation.
        let conversation = Conversation::new(vec![
            Message::text(Role::User, "Hi"),
            renderer.parse(&calls).unwrap().with_sampled_tokens(calls.clone()),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("1")),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("2")),
        ]);
        let rendered_conversation = renderer.render(&conversation).unwrap();
        let expected = rendered(
            tokenizer,
            &[
                (user, false),
                (calls_text, true),
                (
                    "response:a{value:<|\"|>1<|\"|>}<tool_response|><|tool_response>response:b{value:<|\"|>2<|\"|>}\
                    <tool_response|>",
                    false,
                ),
            ],
            Vec::new(),
        )
        .unwrap();
        assert_eq!(rendered_conversation.tokens(), expected.tokens());
        assert_eq!(rendered_conversation.supervision(), expected.supervision());
        assert_eq!(renderer.render_prompt(&conversation).unwrap().tokens(), expected.tokens());

        // Identified results can arrive out of order. A later user message closes the turn of the model.
        let first = ToolCall::new("a", JsonValue::Object(Vec::new())).unwrap().with_id("x");
        let second = ToolCall::new("b", JsonValue::Object(Vec::new())).unwrap().with_id("y");
        let conversation = Conversation::new(vec![
            Message::text(Role::User, "Hi"),
            Message::new(Role::Assistant)
                .with_tool_call(first)
                .with_tool_call(second)
                .with_sampled_tokens(calls),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("2").with_call_id("y")),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("1").with_name("a")),
            Message::text(Role::User, "Thanks"),
        ]);
        let rendered_conversation = renderer.render(&conversation).unwrap();
        let expected = rendered(
            tokenizer,
            &[
                (user, false),
                (calls_text, true),
                (
                    "response:b{value:<|\"|>2<|\"|>}<tool_response|><|tool_response>response:a{value:<|\"|>1<|\"|>}\
                    <tool_response|><turn|>\n<|turn>user\nThanks<turn|>\n",
                    false,
                ),
            ],
            Vec::new(),
        )
        .unwrap();
        assert_eq!(rendered_conversation.tokens(), expected.tokens());
        assert_eq!(rendered_conversation.supervision(), expected.supervision());
    }

    #[test]
    fn test_gemma_renderer_render_sampled_tokens_tool_continuations() {
        let renderer = renderer(GemmaTemplate::V4E2B);
        let tokenizer = renderer.tokenizer();
        let user = "<bos><|turn>user\nHi<turn|>\n<|turn>model\n";

        // A sampled response continues the turn that the results of a tool call of an earlier message leave open.
        let conversation = Conversation::new(vec![
            Message::text(Role::User, "Hi"),
            Message::new(Role::Assistant).with_tool_call(ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap()),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("A")),
        ]);
        let prompt = renderer.render_prompt(&conversation).unwrap();
        let conversation = conversation
            .with_message(Message::new(Role::Assistant).with_sampled_tokens(tokens(tokenizer, "Done<turn|>")));
        let rendered_conversation = renderer.render(&conversation).unwrap();
        let expected = rendered(
            tokenizer,
            &[
                (user, false),
                ("<|tool_call>call:f{}<tool_call|><|tool_response>", true),
                ("response:f{value:<|\"|>A<|\"|>}<tool_response|>", false),
                ("Done<turn|>", true),
                ("\n", false),
            ],
            Vec::new(),
        )
        .unwrap();
        assert_eq!(rendered_conversation.tokens(), expected.tokens());
        assert_eq!(rendered_conversation.supervision(), expected.supervision());
        assert_eq!(&rendered_conversation.tokens()[..prompt.tokens().len()], prompt.tokens());

        // An assistant message without sampled tokens continues the turn that the results of sampled calls leave open.
        let calls_text = "<|tool_call>call:a{}<tool_call|><|tool_call>call:b{}<tool_call|><|tool_response>";
        let calls = tokens(tokenizer, calls_text);
        let conversation = Conversation::new(vec![
            Message::text(Role::User, "Hi"),
            renderer.parse(&calls).unwrap().with_sampled_tokens(calls.clone()),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("1")),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("2")),
            Message::text(Role::Assistant, "Done"),
        ]);
        let rendered_conversation = renderer.render(&conversation).unwrap();
        let expected = rendered(
            tokenizer,
            &[
                (user, false),
                (calls_text, true),
                (
                    "response:a{value:<|\"|>1<|\"|>}<tool_response|><|tool_response>response:b{value:<|\"|>2<|\"|>}\
                    <tool_response|>",
                    false,
                ),
                ("Done<turn|>", true),
                ("\n", false),
            ],
            Vec::new(),
        )
        .unwrap();
        assert_eq!(rendered_conversation.tokens(), expected.tokens());
        assert_eq!(rendered_conversation.supervision(), expected.supervision());

        // Without results, a user turn follows the sampled response marker as it follows the marker of other calls.
        let conversation = Conversation::new(vec![
            Message::text(Role::User, "Hi"),
            Message::new(Role::Assistant).with_sampled_tokens(calls),
            Message::text(Role::User, "Thanks"),
        ]);
        let rendered_conversation = renderer.render(&conversation).unwrap();
        let expected = rendered(
            tokenizer,
            &[(user, false), (calls_text, true), ("<|turn>user\nThanks<turn|>\n", false)],
            Vec::new(),
        )
        .unwrap();
        assert_eq!(rendered_conversation.tokens(), expected.tokens());
        assert_eq!(rendered_conversation.supervision(), expected.supervision());
    }

    #[test]
    fn test_gemma_renderer_render_sampled_tokens_malformed_call() {
        let renderer = renderer(GemmaTemplate::V4E2B);
        let tokenizer = renderer.tokenizer();
        let user = "<bos><|turn>user\nHi<turn|>\n<|turn>model\n";

        // Sampled tokens that do not parse are rendered as they are, and a named tool result can follow them.
        let malformed = tokens(tokenizer, "<|tool_call>call:f{<|tool_response>");
        assert!(matches!(
            renderer.parse(&malformed),
            Err(RendererError::MalformedResponse { message })
                if message == "the tool call at position 0 ends without `<tool_call|>`",
        ));
        let conversation = Conversation::new(vec![
            Message::text(Role::User, "Hi"),
            Message::new(Role::Assistant).with_sampled_tokens(malformed),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("A").with_name("f")),
        ]);
        let rendered_conversation = renderer.render(&conversation).unwrap();
        let expected = rendered(
            tokenizer,
            &[
                (user, false),
                ("<|tool_call>call:f{<|tool_response>", true),
                ("response:f{value:<|\"|>A<|\"|>}<tool_response|>", false),
            ],
            Vec::new(),
        )
        .unwrap();
        assert_eq!(rendered_conversation.tokens(), expected.tokens());
        assert_eq!(rendered_conversation.supervision(), expected.supervision());
    }

    #[test]
    fn test_gemma_renderer_render_response_tokens_unfinished() {
        let renderer = renderer(GemmaTemplate::V4E2B);
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")])
            .with_reasoning_effort(ReasoningEffort::Named("enabled".to_string()));
        let base = renderer.render_prompt(&conversation).unwrap();
        let prefix = Message::new(Role::Assistant).with_reasoning("Hm").with_is_complete(false);
        let prompt = renderer.render_prompt(&conversation.clone().with_message(prefix)).unwrap();

        // Only the authored prefix opens the thought. The next user turn must close it.
        let sampled = tokens(renderer.tokenizer(), "B");
        let response_tokens = ResponseTokens::from_prompts(&base, &prompt, sampled.clone()).unwrap();
        let conversation = conversation
            .with_message(Message::new(Role::Assistant).with_response_tokens(response_tokens))
            .with_message(Message::text(Role::User, "Go on"));
        let rendered = renderer.render(&conversation).unwrap();
        assert_sampled_response(&rendered, &prompt, &sampled, 0);
        assert_eq!(
            &rendered.tokens()[rendered.sampled_spans()[0].end..],
            tokens(renderer.tokenizer(), "<channel|><turn|>\n<|turn>user\nGo on<turn|>\n"),
        );
    }

    #[test]
    fn test_gemma_renderer_render_sampled_tokens_unfinished() {
        let renderer = renderer(GemmaTemplate::V4E2B);
        let tokenizer = renderer.tokenizer();
        let user = "<bos><|turn>user\nHi<turn|>\n<|turn>model\n";

        // A response that sampling left unfinished is rendered as it is at the end of a conversation, and it gets the
        // end of its thought channel and of its turn as context before a later message.
        let unfinished = Message::new(Role::Assistant).with_sampled_tokens(tokens(tokenizer, "<|channel>thought\nHm"));
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi"), unfinished]);
        let rendered_conversation = renderer.render(&conversation).unwrap();
        let expected = rendered(tokenizer, &[(user, false), ("<|channel>thought\nHm", true)], Vec::new()).unwrap();
        assert_eq!(rendered_conversation.tokens(), expected.tokens());
        assert_eq!(rendered_conversation.supervision(), expected.supervision());

        let conversation = conversation.with_message(Message::text(Role::User, "Go on"));
        let rendered_conversation = renderer.render(&conversation).unwrap();
        let expected = rendered(
            tokenizer,
            &[
                (user, false),
                ("<|channel>thought\nHm", true),
                ("<channel|><turn|>\n<|turn>user\nGo on<turn|>\n", false),
            ],
            Vec::new(),
        )
        .unwrap();
        assert_eq!(rendered_conversation.tokens(), expected.tokens());
        assert_eq!(rendered_conversation.supervision(), expected.supervision());

        // Sampling starts again from the prompt for the messages after the unfinished response.
        let next_prompt = renderer.render_prompt(&conversation).unwrap();
        let conversation = conversation
            .with_message(Message::new(Role::Assistant).with_sampled_tokens(tokens(tokenizer, "Ok<turn|>")));
        let rendered_conversation = renderer.render(&conversation).unwrap();
        let start = tokens(tokenizer, user).len();
        let next_start = next_prompt.tokens().len();
        assert_eq!(next_prompt.tokens(), [expected.tokens(), &tokens(tokenizer, "<|turn>model\n")].concat());
        assert_eq!(next_prompt.supervision(), [expected.supervision(), &[false; 7]].concat());
        assert_eq!(rendered_conversation.tokens(), [next_prompt.tokens(), &tokens(tokenizer, "Ok<turn|>\n")].concat());
        assert_eq!(
            rendered_conversation.supervision(),
            [next_prompt.supervision(), &[true, true, true, false]].concat(),
        );
        assert_eq!(rendered_conversation.sampled_spans(), &[start..start + 11, next_start..next_start + 3]);

        // Outside the thought channel, the end of the turn is enough. An assistant message starts a new turn after it.
        let conversation = Conversation::new(vec![
            Message::text(Role::User, "Hi"),
            Message::new(Role::Assistant)
                .with_sampled_tokens(tokens(tokenizer, "<|channel>thought\nHm\n<channel|>Hel")),
            Message::text(Role::Assistant, "Hello"),
        ]);
        let rendered_conversation = renderer.render(&conversation).unwrap();
        let expected = rendered(
            tokenizer,
            &[
                (user, false),
                ("<|channel>thought\nHm\n<channel|>Hel", true),
                ("<turn|>\n<|turn>model\n", false),
                ("Hello<turn|>", true),
                ("\n", false),
            ],
            Vec::new(),
        )
        .unwrap();
        assert_eq!(rendered_conversation.tokens(), expected.tokens());
        assert_eq!(rendered_conversation.supervision(), expected.supervision());

        // The prompt after tool results opens the thought channel when thinking is enabled, so a response that sampling
        // left before the end of that channel is inside it.
        let conversation = Conversation::new(vec![
            Message::text(Role::User, "Hi"),
            Message::new(Role::Assistant).with_tool_call(ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap()),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("A")),
            Message::new(Role::Assistant).with_sampled_tokens(tokens(tokenizer, "Hm")),
            Message::text(Role::User, "Go on"),
        ])
        .with_reasoning_effort(ReasoningEffort::Named("enabled".to_string()));
        let rendered_conversation = renderer.render(&conversation).unwrap();
        let expected = rendered(
            tokenizer,
            &[
                ("<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n", false),
                ("<|tool_call>call:f{}<tool_call|><|tool_response>", true),
                ("response:f{value:<|\"|>A<|\"|>}<tool_response|><|channel>thought\n", false),
                ("Hm", true),
                ("<channel|><turn|>\n<|turn>user\nGo on<turn|>\n", false),
            ],
            Vec::new(),
        )
        .unwrap();
        assert_eq!(rendered_conversation.tokens(), expected.tokens());
        assert_eq!(rendered_conversation.supervision(), expected.supervision());
    }

    #[test]
    fn test_gemma_renderer_render_sampled_tokens_errors() {
        let renderer = renderer(GemmaTemplate::V4E2B);
        let tokenizer = renderer.tokenizer();
        let user = Message::text(Role::User, "Hi");

        // The end of the sequence rules out both generation and a later user message.
        let ended = Message::new(Role::Assistant).with_sampled_tokens(tokens(tokenizer, "Bye<eos>"));
        let conversation = Conversation::new(vec![user.clone(), ended]);
        assert!(matches!(
            renderer.render_prompt(&conversation),
            Err(RendererError::InvalidConversation { message })
                if message == "a prompt cannot follow sampled tokens that end the conversation",
        ));
        assert!(matches!(
            renderer.render(&conversation.with_message(user.clone())),
            Err(RendererError::InvalidConversation { message })
                if message == "the `user` message at index 2 follows sampled tokens that end the conversation with \
                    `<eos>`",
        ));

        // A new prompt or sampled response cannot immediately follow a truncated response.
        let unfinished = Message::new(Role::Assistant).with_sampled_tokens(tokens(tokenizer, "Hel"));
        assert!(matches!(
            renderer.render_prompt(&Conversation::new(vec![user.clone(), unfinished.clone()])),
            Err(RendererError::InvalidConversation { message })
                if message == "a prompt cannot follow sampled tokens that do not end with a stop token",
        ));
        let conversation = Conversation::new(vec![
            Message::text(Role::System, "Be brief."),
            user.clone(),
            unfinished.clone(),
            unfinished,
        ]);
        assert!(matches!(
            renderer.render(&conversation),
            Err(RendererError::InvalidConversation { message })
                if message == "the response in the `assistant` message at index 3 follows sampled tokens that do not \
                    end with a stop token",
        ));

        // Tool results follow only sampled tokens that end with the response marker.
        let finished = Message::new(Role::Assistant).with_sampled_tokens(tokens(tokenizer, "Done<turn|>"));
        let conversation =
            Conversation::new(vec![user, finished, Message::new(Role::Tool).with_tool_result(ToolResult::new("A"))]);
        assert!(matches!(
            renderer.render(&conversation),
            Err(RendererError::InvalidConversation { message }) if message == "unexpected `tool` turn at index 2",
        ));
    }

    #[test]
    fn test_gemma_renderer_render_sampled_tokens_ambiguous_results() {
        let renderer = renderer(GemmaTemplate::V4E2B);
        let tokenizer = renderer.tokenizer();

        // A positional result needs one result per call.
        let calls =
            tokens(tokenizer, "<|tool_call>call:a{}<tool_call|><|tool_call>call:b{}<tool_call|><|tool_response>");
        let assistant = renderer.parse(&calls).unwrap().with_sampled_tokens(calls.clone());
        let conversation =
            Conversation::new(vec![assistant, Message::new(Role::Tool).with_tool_result(ToolResult::new("1"))]);
        assert!(matches!(
            renderer.render(&conversation),
            Err(RendererError::InvalidConversation { message })
                if message == "a tool result in the message at index 1 does not identify a unique call",
        ));

        // Mixing positions with identifiers would assign both results to `b`.
        let assistant = Message::new(Role::Assistant)
            .with_tool_call(ToolCall::new("a", JsonValue::Object(Vec::new())).unwrap().with_id("x"))
            .with_tool_call(ToolCall::new("b", JsonValue::Object(Vec::new())).unwrap().with_id("y"))
            .with_sampled_tokens(calls);
        let conversation = Conversation::new(vec![
            assistant,
            Message::new(Role::Tool).with_tool_result(ToolResult::new("2").with_call_id("y")),
        ]);
        let unidentified = Message::new(Role::Tool).with_tool_result(ToolResult::new("1"));
        assert!(matches!(
            renderer.render(&conversation.clone().with_message(unidentified)),
            Err(RendererError::InvalidConversation { message })
                if message == "a tool result in the message at index 2 does not identify a unique call",
        ));

        // A call identifier can account for at most one result.
        let repeated = Message::new(Role::Tool).with_tool_result(ToolResult::new("1").with_call_id("y"));
        assert!(matches!(
            renderer.render(&conversation.with_message(repeated)),
            Err(RendererError::InvalidConversation { message })
                if message == "a tool result in the message at index 2 does not identify a unique call",
        ));
    }

    #[test]
    fn test_gemma_renderer_render_media() {
        let renderer = renderer(GemmaTemplate::V4E4B);
        let message = Message::new(Role::User)
            .with_content_part(ContentPart::Image { token_count: 2 })
            .with_content_part(ContentPart::video(1, [1, 65].map(Duration::from_secs)))
            .with_content_part(ContentPart::Audio { token_count: 3 });
        let rendered_conversation = renderer.render(&Conversation::new(vec![message])).unwrap();
        let expected_tokens = tokens(
            renderer.tokenizer(),
            "<bos><|turn>user\n<|image><|image|><|image|><image|>00:01 <|image><|video|><image|> \
            01:05 <|image><|video|><image|><|audio><|audio|><|audio|><|audio|><audio|><turn|>\n",
        );
        assert_eq!(rendered_conversation.tokens(), expected_tokens);
        assert_eq!(rendered_conversation.supervision(), vec![false; expected_tokens.len()]);
        assert_eq!(rendered_conversation.image_spans(), from_ref(&(8..10)));
        assert_eq!(rendered_conversation.video_spans(), &[18..19, 28..29]);
        assert_eq!(rendered_conversation.audio_spans(), from_ref(&(31..34)));
    }

    #[test]
    fn test_gemma_renderer_render_video_frames() {
        let renderer = renderer(GemmaTemplate::V4_31B);
        let frames = vec![
            VideoFrame::new(Duration::ZERO, 2),
            VideoFrame::new(VideoTimestamp::from_secs_f64(10.0f64.next_down()).unwrap(), 5),
            VideoFrame::new(Duration::from_secs(65), 1),
        ];
        let message = Message::text(Role::User, "A")
            .with_content_part(ContentPart::Video { frames })
            .with_content_part(ContentPart::Image { token_count: 2 })
            .with_content_part(ContentPart::video(1, [Duration::ZERO; 2]))
            .with_text("B");
        let aligned = renderer.render_with_alignment(&Conversation::new(vec![message])).unwrap();
        let rendered = aligned.output().rendered();

        // The first video uses Ryft's variable frame sizes. Timestamps and delimiters belong to the video part
        // but fall outside the feature spans.
        assert_labels(
            renderer.tokenizer(),
            rendered,
            aligned.output().regions(),
            &[
                ("A", Region::Part { message: 0, part: 0 }),
                (
                    "00:00 <|image><|video|><|video|><image|> \
                    00:09 <|image><|video|><|video|><|video|><|video|><|video|><image|> \
                    01:05 <|image><|video|><image|>",
                    Region::Part { message: 0, part: 1 },
                ),
                ("<|image><|image|><|image|><image|>", Region::Part { message: 0, part: 2 }),
                (
                    "00:00 <|image><|video|><image|> 00:00 <|image><|video|><image|>",
                    Region::Part { message: 0, part: 3 },
                ),
                ("B", Region::Part { message: 0, part: 4 }),
            ],
        );
        assert_eq!(rendered.video_spans(), &[15..17, 26..31, 40..41, 53..54, 63..64]);
        assert_eq!(rendered.image_spans(), from_ref(&(43..45)));
    }

    #[test]
    fn test_gemma_renderer_render_errors() {
        let renderer = renderer(GemmaTemplate::V4_31B);

        // Only the named efforts of this template are valid.
        let conversation = Conversation::default().with_reasoning_effort(ReasoningEffort::Named("high".into()));
        assert!(matches!(
            renderer.render(&conversation),
            Err(RendererError::InvalidConversation { message })
                if message == "the Gemma 4 reasoning effort must be `none` or `enabled`",
        ));

        // System instructions must come first and tool results must follow a call.
        let conversation = Conversation::new(vec![
            Message::text(Role::System, "A"),
            Message::text(Role::User, "B"),
            Message::text(Role::System, "C"),
        ]);
        assert!(matches!(
            renderer.render(&conversation),
            Err(RendererError::InvalidConversation { message }) if message == "unexpected `system` turn at index 2",
        ));
        let conversation =
            Conversation::new(vec![Message::text(Role::System, "A"), Message::text(Role::Developer, "B")]);
        assert!(matches!(
            renderer.render(&conversation),
            Err(RendererError::InvalidConversation { message }) if message == "unexpected `developer` turn at index 1",
        ));
        let conversation = Conversation::new(vec![
            Message::text(Role::User, "A"),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("B")),
        ]);
        assert!(matches!(
            renderer.render(&conversation),
            Err(RendererError::InvalidConversation { message }) if message == "unexpected `tool` turn at index 1",
        ));

        // Validate the role before attempting to serialize an invalid function name.
        let invalid = ToolCall::new("f:", JsonValue::Object(Vec::new())).unwrap();
        let conversation = Conversation::new(vec![Message::text(Role::User, "A").with_tool_call(invalid)]);
        assert!(matches!(
            renderer.render(&conversation),
            Err(RendererError::InvalidConversation { message })
                if message == "the `user` message at index 0 cannot have tool calls",
        ));

        // The format has a single thought channel, which starts the message, and no place for commentary.
        for (message, expected) in [
            (
                Message::text(Role::Assistant, "A").with_reasoning("B"),
                "the Gemma 4 format has no reasoning after another part of the same message",
            ),
            (Message::new(Role::Assistant).with_commentary("A"), "the Gemma 4 format has no commentary"),
        ] {
            assert!(matches!(
                renderer.render(&Conversation::new(vec![message])),
                Err(RendererError::InvalidConversation { message }) if message == expected,
            ));
        }
    }

    #[test]
    fn test_gemma_renderer_render_tool_result_errors() {
        let renderer = renderer(GemmaTemplate::V4E2B);
        let repeated = JsonValue::Object(vec![("x".to_string(), JsonValue::Null), ("x".to_string(), JsonValue::Null)]);
        for (result, expected) in [
            (
                ToolResult::new(vec![ContentPart::Image { token_count: 1 }]),
                "the Gemma 4 renderer accepts only text and JSON in tool results",
            ),
            (ToolResult::new("A").with_is_error(true), "the Gemma 4 format has no failed tool results"),
            (ToolResult::new(repeated), "the result of a call of `f` contains the repeated key `x`"),
        ] {
            let conversation = Conversation::new(vec![
                Message::new(Role::Assistant).with_tool_call(ToolCall::new("f", JsonValue::Object(vec![])).unwrap()),
                Message::new(Role::Tool).with_tool_result(result),
            ]);
            assert!(matches!(
                renderer.render(&conversation),
                Err(RendererError::InvalidConversation { message }) if message == expected,
            ));
        }
    }

    #[test]
    fn test_gemma_renderer_render_media_errors() {
        let renderer = renderer(GemmaTemplate::V4_31B);

        // The message role and checkpoint both constrain the accepted media.
        let message = Message::new(Role::Assistant).with_content_part(ContentPart::Image { token_count: 1 });
        assert!(matches!(
            renderer.render(&Conversation::new(vec![message])),
            Err(RendererError::InvalidConversation { message }) if message == "only user turns allow Gemma 4 media",
        ));
        let message = Message::new(Role::User).with_content_part(ContentPart::Audio { token_count: 2 });
        assert!(matches!(
            renderer.render(&Conversation::new(vec![message])),
            Err(RendererError::InvalidConversation { message })
                if message == "the Gemma 4 31B and 26B-A4B models do not accept audio",
        ));

        let message = Message::new(Role::User).with_content_part(ContentPart::ImageGrid { rows: 2, columns: 3 });
        assert!(matches!(
            renderer.render(&Conversation::new(vec![message])),
            Err(RendererError::InvalidConversation { message }) if message == "the Gemma 4 format has no image grids",
        ));

        // Each video needs at least one frame, in presentation order.
        let message = Message::new(Role::User).with_content_part(ContentPart::video::<VideoTimestamp>(1, []));
        assert!(matches!(
            renderer.render(&Conversation::new(vec![message])),
            Err(RendererError::InvalidConversation { message })
                if message == "video timestamps must be non-empty and in presentation order",
        ));
        let message =
            Message::new(Role::User).with_content_part(ContentPart::video(1, [2, 1].map(Duration::from_millis)));
        assert!(matches!(
            renderer.render(&Conversation::new(vec![message])),
            Err(RendererError::InvalidConversation { message })
                if message == "video timestamps must be non-empty and in presentation order",
        ));

        // Each frame needs a nonempty feature span that fits in the remaining context.
        let frames = vec![VideoFrame::new(Duration::ZERO, 1), VideoFrame::new(Duration::from_secs(1), 0)];
        let message = Message::new(Role::User).with_content_part(ContentPart::Video { frames });
        assert!(matches!(
            renderer.render(&Conversation::new(vec![message])),
            Err(RendererError::InvalidConversation { message })
                if message == "the media span at position 24 must not be empty",
        ));
        let message = Message::new(Role::User).with_content_part(ContentPart::video(usize::MAX, [Duration::ZERO]));
        assert!(matches!(
            renderer.render(&Conversation::new(vec![message])),
            Err(RendererError::InvalidConversation { message })
                if message == format!("cannot append `{}` tokens at position 14 for capacity `262144`", usize::MAX),
        ));
    }

    #[test]
    fn test_gemma_renderer_render_tool_errors() {
        let renderer = renderer(GemmaTemplate::V4_31B);

        let namespace = ToolNamespace::new("files").with_tool(Tool::new("read"));
        assert!(matches!(
            renderer.render(&Conversation::default().with_tool(namespace)),
            Err(RendererError::InvalidConversation { message })
                if message == "the Gemma 4 format has no tool namespaces",
        ));

        // Literal delimiters in a description and punctuation in a bare key would change the grammar.
        let conversation = Conversation::default().with_tool(Tool::new("f").with_description(QUOTE));
        assert!(matches!(
            renderer.render(&conversation),
            Err(RendererError::InvalidConversation { message })
                if message == format!("a Gemma 4 tool string cannot contain `{QUOTE}`"),
        ));
        let conversation = Conversation::default().with_tool(Tool::new("f:"));
        assert!(matches!(
            renderer.render(&conversation),
            Err(RendererError::InvalidConversation { message }) if message == "invalid Gemma 4 tool name or key `f:`",
        ));

        // Every schema needs an unambiguous type.
        for schema in ["{}", r#"{"type":"null"}"#, r#"{"type":"array"}"#, r#"{"type":"string"}"#] {
            let tool = Tool::new("f").with_return_schema(JsonValue::parse(schema).unwrap());
            assert!(matches!(
                renderer.render(&Conversation::default().with_tool(tool)),
                Err(RendererError::InvalidConversation { message })
                    if message == "the Gemma 4 return schema of `f` must declare an object",
            ));
        }

        let schema = JsonValue::parse(r#"{"type":"object","description":1}"#).unwrap();
        let conversation = Conversation::default().with_tool(Tool::new("f").with_return_schema(schema));
        assert!(matches!(
            renderer.render(&conversation),
            Err(RendererError::InvalidConversation { message })
                if message == "the Gemma 4 return description of `f` must be a string",
        ));

        let parameters = JsonValue::parse(r#"{"properties":{"x":{"type":"string"}}}"#).unwrap();
        let conversation = Conversation::default().with_tool(Tool::new("f").with_parameters(parameters));
        assert!(matches!(
            renderer.render(&conversation),
            Err(RendererError::InvalidConversation { message })
                if message == "a Gemma 4 function schema requires a string `type`",
        ));
        let parameters = JsonValue::Object(vec![
            ("type".to_string(), JsonValue::String("object".to_string())),
            ("type".to_string(), JsonValue::String("string".to_string())),
        ]);
        let conversation = Conversation::default().with_tool(Tool::new("f").with_parameters(parameters));
        assert!(matches!(
            renderer.render(&conversation),
            Err(RendererError::InvalidConversation { message })
                if message == "duplicate property `type` in the schema of `f`",
        ));

        // Array elements accept either a single type name or a list of names.
        let parameters =
            JsonValue::parse(r#"{"type":"object","properties":{"x":{"type":"array","items":{"type":1}}}}"#).unwrap();
        let conversation = Conversation::default().with_tool(Tool::new("f").with_parameters(parameters));
        assert!(matches!(
            renderer.render(&conversation),
            Err(RendererError::InvalidConversation { message })
                if message == "the Gemma 4 array element type must be a string or an array of strings",
        ));
        let parameters =
            JsonValue::parse(r#"{"type":"object","properties":{"x":{"type":"array","items":{"type":[1]}}}}"#).unwrap();
        let conversation = Conversation::default().with_tool(Tool::new("f").with_parameters(parameters));
        assert!(matches!(
            renderer.render(&conversation),
            Err(RendererError::InvalidConversation { message })
                if message == "the Gemma 4 array element type names must be strings",
        ));

        // The parts of a tool result are encoded together and can form a delimiter.
        let call = ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap();
        let conversation = Conversation::new(vec![
            Message::new(Role::Assistant).with_tool_call(call),
            Message::new(Role::Tool).with_tool_result(ToolResult::new(vec![
                ContentPart::Text("<|".to_string()),
                ContentPart::Text("\"|>".to_string()),
            ])),
        ]);
        assert!(matches!(
            renderer.render(&conversation),
            Err(RendererError::InvalidConversation { message })
                if message == format!("a Gemma 4 tool string cannot contain `{QUOTE}`"),
        ));

        // Text that exceeds the context is reported before the invalid call after it.
        let conversation = Conversation::new(vec![
            Message::text(Role::Assistant, "A".repeat(262_144)),
            Message::new(Role::Assistant).with_tool_call(ToolCall::new("f:", JsonValue::Object(Vec::new())).unwrap()),
        ]);
        assert!(matches!(
            renderer.render(&conversation),
            Err(RendererError::InvalidConversation { message })
                if message == "cannot append `262144` tokens at position 8 for capacity `262144`",
        ));
    }

    #[test]
    #[ignore = "requires a Gemma 4 31B-IT tokenizer in `RYFT_GEMMA_4_RELEASE_DIRECTORY`"]
    fn test_gemma_renderer_render_release_parity() {
        // Recorded with the 31B-IT template at `68abe48010cb`, Jinja 3.1.6 and tokenizers 0.23.3.
        let renderer = release_renderer();
        assert_eq!(
            renderer.render(&tool_conversation()).unwrap().tokens(),
            &[
                2, 105, 9731, 107, 98, 107, 46, 163688, 236787, 19323, 236782, 7777, 236787, 52, 26588, 236881, 52,
                236764, 19031, 29616, 15921, 29616, 13319, 29616, 7777, 236787, 52, 17698, 52, 236764, 24626, 24845,
                52, 50429, 52, 236764, 52, 89265, 52, 1604, 2084, 236787, 52, 35410, 52, 1263, 14356, 29616, 2084,
                236787, 52, 86752, 52, 5237, 15979, 24845, 52, 13319, 52, 1604, 2084, 236787, 52, 60688, 52, 1807, 47,
                106, 107, 105, 2364, 107, 50429, 236881, 106, 107, 105, 4368, 107, 100, 45518, 107, 11823, 625, 236761,
                107, 101, 48, 6639, 236787, 19323, 236782, 13319, 236787, 52, 50429, 52, 236764, 14356, 236787, 236778,
                236783, 49, 50, 6275, 236787, 19323, 236782, 2394, 236787, 52, 118538, 236888, 52, 236783, 51, 34496,
                236761, 106, 107,
            ],
        );

        // This revision preserves explicit property names such as `type` and `description`.
        assert_eq!(
            renderer.render(&schema_conversation()).unwrap().tokens(),
            &[
                2, 105, 9731, 107, 10979, 236743, 46, 163688, 236787, 236760, 236782, 7777, 236787, 52, 52, 236764,
                19031, 29616, 15921, 29616, 7633, 29616, 7633, 29616, 15921, 29616, 15979, 29616, 2084, 236787, 52,
                86752, 52, 5237, 2084, 236787, 52, 60688, 52, 1263, 2084, 236787, 52, 48832, 52, 1263, 35951, 29616,
                35951, 236787, 3397, 236764, 15921, 29616, 236749, 29616, 2084, 236787, 52, 86752, 52, 5237, 2084,
                236787, 52, 60688, 52, 1263, 15921, 29616, 7633, 29616, 2084, 24845, 52, 86752, 52, 236764, 52, 14057,
                52, 59117, 2084, 236787, 52, 48832, 52, 1263, 2084, 29616, 15921, 29616, 7777, 29616, 2084, 236787, 52,
                35410, 52, 5237, 2084, 236787, 52, 60688, 52, 5237, 15979, 24845, 52, 2084, 52, 1604, 2084, 236787, 52,
                60688, 52, 1807, 47, 106, 107,
            ],
        );

        // Gemma4Processor in Transformers 5.27.1 truncates each timestamp to whole seconds.
        let frame_rate = 30_000.0 / 1_001.0;
        let timestamps =
            [0, 299, 1_500, 1_800].map(|index| VideoTimestamp::from_secs_f64(index as f64 / frame_rate).unwrap());
        let message = Message::new(Role::User).with_content_part(ContentPart::video(2, timestamps));
        let rendered = renderer.render(&Conversation::new(vec![message])).unwrap();
        assert_eq!(
            rendered.tokens(),
            &[
                2, 105, 2364, 107, 236771, 236771, 236787, 236771, 236771, 236743, 255999, 258884, 258884, 258882,
                236743, 236771, 236771, 236787, 236771, 236819, 236743, 255999, 258884, 258884, 258882, 236743, 236771,
                236771, 236787, 236810, 236771, 236743, 255999, 258884, 258884, 258882, 236743, 236771, 236770, 236787,
                236771, 236771, 236743, 255999, 258884, 258884, 258882, 106, 107,
            ],
        );
        assert_eq!(rendered.video_spans(), &[11..13, 22..24, 33..35, 44..46]);
    }

    #[test]
    fn test_gemma_renderer_render_with_alignment() {
        let renderer = renderer(GemmaTemplate::V4E4B);
        let arguments = JsonValue::parse(r#"{"a":"b"}"#).unwrap();
        let conversation = Conversation::new(vec![
            Message::new(Role::System).with_content_part(ContentPart::Text(" Hi ".to_string())),
            Message::text(Role::User, "See ")
                .with_content_part(ContentPart::Text(" ".to_string()))
                .with_content_part(ContentPart::Image { token_count: 2 })
                .with_content_part(ContentPart::video(1, [1, 65].map(Duration::from_secs))),
            Message::new(Role::Assistant)
                .with_reasoning("Hm")
                .with_text("Done")
                .with_tool_call(ToolCall::new("f", arguments).unwrap().with_id("call")),
            Message::new(Role::Tool).with_tool_result(
                ToolResult::new(vec![ContentPart::Text("x".to_string()), ContentPart::Text("y".to_string())])
                    .with_call_id("call"),
            ),
            Message::text(Role::Assistant, "Bye"),
        ])
        .with_tool(Tool::new("f"))
        .with_reasoning_effort(ReasoningEffort::Named("enabled".to_string()));
        let aligned = renderer.render_with_alignment(&conversation).unwrap();
        assert_eq!(aligned.output().rendered(), &renderer.render(&conversation).unwrap());

        // The tool result repeats the name of the call, so the name comes from the message with the call.
        assert_origins(
            renderer.tokenizer(),
            &aligned,
            &[
                ("<bos><|turn>system\n<|think|>\n", &[]),
                ("Hi", &[0]),
                (" <|tool>declaration:f{description:<|\"|><|\"|>}<tool|><turn|>\n<|turn>user\n", &[]),
                ("See", &[1]),
                ("<|image>", &[]),
                ("<|image|><|image|>", &[1]),
                ("<image|>00:01 <|image>", &[]),
                ("<|video|>", &[1]),
                ("<image|> 01:05 <|image>", &[]),
                ("<|video|>", &[1]),
                ("<image|><turn|>\n<|turn>model\n<|channel>thought\n", &[]),
                ("Hm", &[2]),
                ("\n<channel|><|tool_call>call:", &[]),
                ("f{a:", &[2]),
                ("<|\"|>", &[]),
                ("b", &[2]),
                ("<|\"|>", &[]),
                ("}", &[2]),
                ("<tool_call|><|tool_response>response:", &[]),
                ("f", &[2]),
                ("{value:<|\"|>", &[]),
                ("xy", &[3]),
                ("<|\"|>}<tool_response|>", &[]),
                ("Done", &[2]),
                ("Bye", &[4]),
                ("<turn|>\n", &[]),
            ],
        );

        // A call, its results and the next response share a turn. The line breaks between turns belong to none.
        assert_labels(
            renderer.tokenizer(),
            aligned.output().rendered(),
            aligned.output().turns(),
            &[
                (
                    "<|turn>system\n<|think|>\nHi <|tool>declaration:f{description:<|\"|><|\"|>}<tool|><turn|>",
                    Turn::new(0, vec![0]),
                ),
                (
                    "<|turn>user\nSee<|image><|image|><|image|><image|>00:01 <|image><|video|><image|> 01:05 \
                    <|image><|video|><image|><turn|>",
                    Turn::new(1, vec![1]),
                ),
                (
                    "<|turn>model\n<|channel>thought\nHm\n<channel|><|tool_call>call:f{a:<|\"|>b<|\"|>}<tool_call|>\
                    <|tool_response>response:f{value:<|\"|>xy<|\"|>}<tool_response|>DoneBye<turn|>",
                    Turn::new(2, vec![2, 3, 4]),
                ),
            ],
        );
        assert_labels(
            renderer.tokenizer(),
            aligned.output().rendered(),
            aligned.output().regions(),
            &[
                ("<|think|>", Region::Setting),
                ("Hi", Region::Part { message: 0, part: 0 }),
                ("<|tool>declaration:f{description:<|\"|><|\"|>}<tool|>", Region::ToolDeclaration { tool: 0 }),
                ("See", Region::Part { message: 1, part: 0 }),
                ("<|image><|image|><|image|><image|>", Region::Part { message: 1, part: 2 }),
                (
                    "00:01 <|image><|video|><image|> 01:05 <|image><|video|><image|>",
                    Region::Part { message: 1, part: 3 },
                ),
                ("<|channel>thought\nHm\n<channel|>", Region::Part { message: 2, part: 0 }),
                ("<|tool_call>call:f{a:<|\"|>b<|\"|>}<tool_call|>", Region::Part { message: 2, part: 2 }),
                (
                    "<|tool_response>response:f{value:<|\"|>xy<|\"|>}<tool_response|>",
                    Region::Part { message: 3, part: 0 },
                ),
                ("Done", Region::Part { message: 2, part: 1 }),
                ("Bye", Region::Part { message: 4, part: 0 }),
            ],
        );
    }

    #[test]
    fn test_gemma_renderer_render_prompt() {
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        let prefix = "<bos><|turn>user\nHi<turn|>\n<|turn>model\n";
        for template in [GemmaTemplate::V4E2B, GemmaTemplate::V4E4B] {
            let renderer = renderer(template);
            assert_eq!(
                renderer.render_prompt(&conversation),
                rendered(renderer.tokenizer(), &[(prefix, false)], Vec::new()),
            );
        }

        let renderer = renderer(GemmaTemplate::V4_31B);
        assert_eq!(
            renderer.render_prompt(&conversation),
            rendered(renderer.tokenizer(), &[(prefix, false), ("<|channel>thought\n<channel|>", false)], Vec::new()),
        );

        // Whitespace leaves the model turn open, so thinking starts immediately after the tool results.
        let call = ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap();
        let conversation = Conversation::new(vec![
            Message::text(Role::User, "Hi"),
            Message::text(Role::Assistant, " ").with_tool_call(call),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("A")),
        ])
        .with_reasoning_effort(ReasoningEffort::Named("enabled".into()));
        assert_eq!(
            renderer.render_prompt(&conversation),
            rendered(
                renderer.tokenizer(),
                &[
                    ("<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n", false),
                    ("<|tool_call>call:f{}<tool_call|><|tool_response>", true),
                    ("response:f{value:<|\"|>A<|\"|>}<tool_response|>", false),
                    ("<|channel>thought\n", false),
                ],
                Vec::new(),
            ),
        );
    }

    #[test]
    fn test_gemma_renderer_render_prompt_after_tool_content() {
        // The template still selects the prefix for tool results when assistant text closed the turn.
        let renderer = renderer(GemmaTemplate::V4_31B);
        let tokenizer = renderer.tokenizer();
        let call = ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap();
        let conversation = Conversation::new(vec![
            Message::text(Role::Assistant, "answer").with_tool_call(call),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("A")),
        ]);
        let prompt = renderer.render_prompt(&conversation).unwrap();
        assert!(prompt.tokens().ends_with(&tokens(tokenizer, "answer<turn|>\n")));

        let conversation = conversation.with_reasoning_effort(ReasoningEffort::Named("enabled".into()));
        let prompt = renderer.render_prompt(&conversation).unwrap();
        assert!(prompt.tokens().ends_with(&tokens(tokenizer, "answer<turn|>\n<|channel>thought\n")));
    }

    #[test]
    fn test_gemma_renderer_render_prompt_incomplete_message() {
        let small_renderer = renderer(GemmaTemplate::V4E2B);
        let renderer = renderer(GemmaTemplate::V4_31B);
        let call = ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap();
        let assistant = Message::new(Role::Assistant);
        let user = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        let thinking = user.clone().with_reasoning_effort(ReasoningEffort::Named("enabled".to_string()));
        let results = thinking
            .clone()
            .with_message(assistant.clone().with_tool_call(call.clone()))
            .with_message(Message::new(Role::Tool).with_tool_result(ToolResult::new("1")));
        for (conversation, message, expected) in [
            // Without thinking, the prompt ends with an empty thought channel, so the message starts with its text.
            (&user, assistant.clone().with_text(" The answer is "), "The answer is"),
            (&user, assistant.clone().with_tool_call(call), "<|tool_call>call:f{}<tool_call|>"),
            // Reasoning stays open if it is the last part, and any part after it closes its channel.
            (&thinking, assistant.clone().with_reasoning("Hm"), "<|channel>thought\nHm"),
            (&thinking, assistant.clone().with_reasoning(""), "<|channel>thought\n"),
            (&thinking, assistant.clone().with_reasoning("Hm").with_text("A"), "<|channel>thought\nHm\n<channel|>A"),
            // After tool results, the prompt already opens the thought channel.
            (&results, assistant.clone().with_reasoning("Hm"), "Hm"),
            (&results, assistant.with_text("A"), "<channel|>A"),
        ] {
            assert_continued(&renderer, renderer.tokenizer(), conversation, message, expected);
        }

        // The smaller models have no thought channel after the header, which still stays apart from the text.
        let message = Message::text(Role::Assistant, "A");
        assert_continued(&small_renderer, small_renderer.tokenizer(), &user, message, "A");
    }

    #[test]
    fn test_gemma_renderer_render_prompt_incomplete_sampled_tokens() {
        let renderer = renderer(GemmaTemplate::V4_31B);
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        for response in ["The answer is<turn|>", "<|tool_call>call:f{}<tool_call|><|tool_response>"] {
            assert_resumed(&renderer, &conversation, &tokens(renderer.tokenizer(), response));
        }
    }

    #[test]
    fn test_gemma_renderer_render_prompt_incomplete_message_errors() {
        let renderer = renderer(GemmaTemplate::V4_31B);
        let user = Message::text(Role::User, "Hi");
        let sampled = Message::new(Role::Assistant).with_sampled_tokens(tokens(renderer.tokenizer(), "A"));
        let call = ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap();
        for (messages, expected) in [
            (
                vec![user.clone(), Message::new(Role::Assistant).with_reasoning("Hm").with_is_complete(false)],
                "reasoning in an incomplete Gemma 4 message requires the reasoning effort `enabled`",
            ),
            (
                vec![user.clone(), Message::text(Role::Assistant, "A").with_reasoning("").with_is_complete(false)],
                "the Gemma 4 format has no reasoning after another part of the same message",
            ),
            (
                vec![user.clone(), Message::text(Role::Assistant, "A").with_tool_call(call).with_is_complete(false)],
                "a tool call cannot follow text in an incomplete Gemma 4 message, because the format writes the text \
                after the calls",
            ),
            (
                vec![user, sampled, Message::text(Role::Assistant, "B").with_is_complete(false)],
                "the response in the `assistant` message at index 2 follows sampled tokens that do not end with a stop \
                token",
            ),
        ] {
            assert!(matches!(
                renderer.render_prompt(&Conversation::new(messages)),
                Err(RendererError::InvalidConversation { message }) if message == expected,
            ));
        }
    }

    #[test]
    #[ignore = "requires a Gemma 4 31B-IT tokenizer in `RYFT_GEMMA_4_RELEASE_DIRECTORY`"]
    fn test_gemma_renderer_render_prompt_release_parity() {
        // The release template at `68abe48010cb` supplies the empty thought channel before sampling.
        let renderer = release_renderer();
        let tokenizer = renderer.tokenizer();

        // A list with one developer text retains the space after the text.
        let instructions = Message::new(Role::Developer).with_content_part(ContentPart::Text(" Hi ".to_string()));
        let conversation = Conversation::new(vec![instructions, Message::text(Role::User, "Hi")]);
        assert_eq!(
            renderer.render_prompt(&conversation).unwrap().tokens(),
            &[
                2, 105, 9731, 107, 10979, 236743, 106, 107, 105, 2364, 107, 10979, 106, 107, 105, 4368, 107, 100,
                45518, 107, 101
            ],
        );

        // With thinking enabled, the return schema follows the parameters in the same declaration.
        let weather = Tool::new("weather")
            .with_description("Forecast.")
            .with_parameters(JsonValue::parse(r#"{"type":"object"}"#).unwrap())
            .with_return_schema(JsonValue::parse(r#"{"type":"object","description":"Weather."}"#).unwrap());
        let conversation =
            Conversation::new(vec![Message::text(Role::Developer, " Be brief. "), Message::text(Role::User, "Hi")])
                .with_tool(weather)
                .with_reasoning_effort(ReasoningEffort::Named("enabled".to_string()));
        assert_eq!(
            renderer.render_prompt(&conversation).unwrap().tokens(),
            &[
                2, 105, 9731, 107, 98, 107, 3912, 8652, 236761, 46, 163688, 236787, 19323, 236782, 7777, 236787, 52,
                101170, 236761, 52, 236764, 19031, 29616, 2084, 236787, 52, 60688, 52, 1263, 6275, 29616, 7777, 236787,
                52, 26588, 236761, 52, 236764, 2084, 236787, 52, 60688, 52, 1807, 47, 106, 107, 105, 2364, 107, 10979,
                106, 107, 105, 4368, 107,
            ],
        );

        let conversation = Conversation::new(vec![Message::text(Role::User, " Paris? ")]);
        let prompt = renderer.render_prompt(&conversation).unwrap();
        assert_eq!(
            prompt.tokens(),
            &[2, 105, 2364, 107, 50429, 236881, 106, 107, 105, 4368, 107, 100, 45518, 107, 101],
        );

        // The model spells `Hello` in two pieces, which the release tokenizer does not produce for that text.
        let pieces = [tokens(tokenizer, "Hel"), tokens(tokenizer, "lo")].concat();
        assert_ne!(pieces, tokens(tokenizer, "Hello"));
        let sampled = [pieces, tokens(tokenizer, "<turn|>")].concat();
        let response = renderer.parse(&sampled).unwrap();
        assert_eq!(response, Message::text(Role::Assistant, "Hello"));

        // The next prompt keeps the sampled spelling after the first prompt.
        let conversation = conversation
            .with_message(response.with_sampled_tokens(sampled.clone()))
            .with_message(Message::text(Role::User, "Bye"));
        let next_prompt = renderer.render_prompt(&conversation).unwrap();
        assert_sampled_response(&next_prompt, &prompt, &sampled, 0);
    }

    #[test]
    fn test_gemma_renderer_render_prompt_with_alignment() {
        // The text after the result ends the turn, but the response to it has no header and continues the turn.
        let renderer = renderer(GemmaTemplate::V4_31B);
        let call = ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap();
        let conversation = Conversation::new(vec![
            Message::text(Role::Assistant, "answer").with_tool_call(call),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("A")),
        ])
        .with_reasoning_effort(ReasoningEffort::Named("enabled".to_string()));
        let aligned = renderer.render_prompt_with_alignment(&conversation).unwrap();
        assert_eq!(aligned.output().rendered(), &renderer.render_prompt(&conversation).unwrap());

        let answer = "<|turn>model\n<|tool_call>call:f{}<tool_call|><|tool_response>response:f{value:<|\"|>A<|\"|>}\
            <tool_response|>answer<turn|>";
        assert_labels(
            renderer.tokenizer(),
            aligned.output().rendered(),
            aligned.output().turns(),
            &[
                ("<|turn>system\n<|think|>\n<turn|>", Turn::new(0, vec![])),
                (answer, Turn::new(1, vec![0, 1])),
                ("<|channel>thought\n", Turn::new(1, vec![0, 1])),
            ],
        );
        let (range, region) = aligned.output().regions().entries().last().unwrap();
        assert_eq!(*region, Region::GenerationPrefix);
        assert_eq!(aligned.output().turns().entries().last().unwrap().0, *range);

        // The prefix belongs to the turn of a sampled response but does not come from its message.
        let sampled = tokens(renderer.tokenizer(), "Hm\n<channel|>B<turn|>");
        let conversation = conversation.with_message(Message::new(Role::Assistant).with_sampled_tokens(sampled));
        let aligned = renderer.render_with_alignment(&conversation).unwrap();
        let conversation = aligned.output();
        assert_eq!(
            aligned.alignment().targets(from_ref(&(2..3)), Projection::Contained).as_deref(),
            Ok(conversation.rendered().sampled_spans()),
        );
        assert_labels(
            renderer.tokenizer(),
            conversation.rendered(),
            conversation.turns(),
            &[
                ("<|turn>system\n<|think|>\n<turn|>", Turn::new(0, vec![])),
                (answer, Turn::new(1, vec![0, 1, 2])),
                ("<|channel>thought\nHm\n<channel|>B<turn|>", Turn::new(1, vec![0, 1, 2])),
            ],
        );
    }

    #[test]
    fn test_gemma_renderer_stop_tokens() {
        assert_eq!(renderer(GemmaTemplate::V4E2B).stop_tokens(), &[257, 258, 259]);
    }

    #[test]
    fn test_gemma_renderer_parse() {
        let renderer = renderer(GemmaTemplate::V4E2B);
        let response = "<|channel>thought\nThink.\n<channel|><|tool_call>call:f{a:[true,null,{b:<|\"|>hi: {x}<|\"|>}]}\
                        <tool_call|><|tool_response>";
        let arguments = JsonValue::parse(r#"{"a":[true,null,{"b":"hi: {x}"}]}"#).unwrap();
        let expected = Message::new(Role::Assistant)
            .with_reasoning("Think.")
            .with_tool_call(ToolCall::new("f", arguments).unwrap());
        assert_eq!(renderer.parse(&tokens(renderer.tokenizer(), response)), Ok(expected));

        // A response that starts inside the thought channel that the prompt opened has its reasoning before the end of
        // the channel.
        assert_eq!(
            renderer.parse(&tokens(renderer.tokenizer(), "Think.\n<channel|>Visible.<turn|>")),
            Ok(Message::new(Role::Assistant).with_reasoning("Think.").with_text("Visible.")),
        );
        assert_eq!(
            renderer.parse(&tokens(renderer.tokenizer(), "<channel|>Visible.")),
            Ok(Message::text(Role::Assistant, "Visible.")),
        );
    }

    #[test]
    fn test_gemma_renderer_parse_part_order() {
        // The model can write text before and between its tool calls, although the template moves it behind them.
        let renderer = renderer(GemmaTemplate::V4E2B);
        let call = ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap();
        assert_eq!(
            renderer.parse(&tokens(
                renderer.tokenizer(),
                "<|channel>thought\nHm\n<channel|>A<|tool_call>call:f{}<tool_call|>B<|tool_call>call:f{}<tool_call|>\
                <|tool_response>",
            )),
            Ok(Message::new(Role::Assistant)
                .with_reasoning("Hm")
                .with_text("A")
                .with_tool_call(call.clone())
                .with_text("B")
                .with_tool_call(call)),
        );
    }

    #[test]
    fn test_gemma_renderer_parse_errors() {
        let renderer = renderer(GemmaTemplate::V4E2B);

        // The first stop ends the response even when a later token is also a stop.
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "Hi<turn|><eos>")),
            Err(RendererError::MalformedResponse { message })
                if message == "unexpected token at position 3 after the stop token",
        ));

        // Only a complete thought channel can precede visible output.
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "<|channel>thought\nHmm")),
            Err(RendererError::MalformedResponse { message })
                if message == "the thought channel at position 0 ends without `<channel|>`",
        ));
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "<|channel>idea\n<channel|>")),
            Err(RendererError::MalformedResponse { message })
                if message == "the thought channel at position 0 does not start with `thought` and a newline",
        ));

        // Tool calls require balanced markers and ordinary payload text between delimiters.
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "<|tool_call>")),
            Err(RendererError::MalformedResponse { message })
                if message == "the tool call at position 0 ends without `<tool_call|>`",
        ));
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "<|tool_call>call:f{x:<|turn>}<tool_call|>")),
            Err(RendererError::MalformedResponse { message })
                if message == "unexpected control token at position 10",
        ));
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "<|tool_call>call:f<tool_call|>")),
            Err(RendererError::MalformedResponse { message })
                if message == "unexpected control token at position 7",
        ));

        // The function and argument names must fit the unquoted grammar.
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "<|tool_call>f{}<tool_call|>")),
            Err(RendererError::MalformedResponse { message })
                if message == "the tool call at position 0 does not start with `call:`",
        ));
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "<|tool_call>call:f:g{}<tool_call|>")),
            Err(RendererError::MalformedResponse { message })
                if message == "invalid function name in the tool call at position 0",
        ));
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "<|tool_call>call:f{a\\b:1}<tool_call|>")),
            Err(RendererError::MalformedResponse { message })
                if message == "invalid argument name in the tool call at position 0",
        ));

        // String values require Gemma delimiters.
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "<|tool_call>call:f{a:\"x\"}<tool_call|>")),
            Err(RendererError::MalformedResponse { message })
                if message == "the tool call at position 0 has a string without `<|\"|>`",
        ));
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "<|tool_call>call:f{a:<|\"|>x}<tool_call|>")),
            Err(RendererError::MalformedResponse { message })
                if message == "the tool call at position 0 ends inside a string",
        ));

        // The converted argument object must be valid JSON.
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "<|tool_call>call:f{a:1<tool_call|>")),
            Err(RendererError::MalformedResponse { message })
                if message == "the arguments of the tool call at position 0 are not valid: invalid JSON: unexpected \
                end of input at byte 6",
        ));
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "<|tool_call>call:f{a:None}<tool_call|>")),
            Err(RendererError::MalformedResponse { message })
                if message == "the arguments of the tool call at position 0 are not valid: invalid JSON: unexpected \
                character at byte 5",
        ));
    }

    #[test]
    fn test_gemma_renderer_parse_with_regions() {
        let renderer = renderer(GemmaTemplate::V4E2B);
        let call = ToolCall::new("f", JsonValue::parse(r#"{"x":"a"}"#).unwrap()).unwrap();
        let message = Message::new(Role::Assistant)
            .with_reasoning("Hm.")
            .with_tool_call(call.clone())
            .with_tool_call(call);
        assert_parsed_regions(&renderer, &message);
        assert_parsed_regions(&renderer, &Message::new(Role::Assistant).with_reasoning("Hm.").with_text("Hi"));

        // The prompt can already contain the start of the thought channel. An empty channel has no region.
        assert_response_regions(
            &renderer,
            renderer.tokenizer(),
            "Hm.\n<channel|>Hi<turn|>",
            &[("Hm.\n<channel|>", Region::Part { message: 0, part: 0 }), ("Hi", Region::Part { message: 0, part: 1 })],
        );
        assert_response_regions(
            &renderer,
            renderer.tokenizer(),
            "<|channel>thought\n<channel|>Hi",
            &[("Hi", Region::Part { message: 0, part: 0 })],
        );
    }

    #[test]
    fn test_gemma_renderer_response_parser() {
        let renderer = renderer(GemmaTemplate::V4_31B);
        let parse = |prompt: &RenderedConversation, response: &str| {
            let tokens = tokens(renderer.tokenizer(), response);
            renderer.response_parser(prompt).unwrap().parse(&tokens)
        };

        // The same tokens are visible text in a fresh turn and an unfinished thought after a tool result.
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")])
            .with_reasoning_effort(ReasoningEffort::Named("enabled".into()));
        let prompt = renderer.render_prompt(&conversation).unwrap();
        let (message, regions) = parse(&prompt, "Hm<turn|>").unwrap();
        assert_eq!(message, Message::text(Role::Assistant, "Hm"));
        assert_eq!(regions.entries(), &[(0..2, Region::Part { message: 0, part: 0 })]);

        // The end of a channel that the prompt did not open is malformed only with the prompt.
        let response = "Hm\n<channel|>Yes<turn|>";
        assert!(renderer.parse(&tokens(renderer.tokenizer(), response)).is_ok());
        assert!(matches!(
            parse(&prompt, response),
            Err(RendererError::MalformedResponse { message }) if message == "unexpected control token at position 3",
        ));

        // The prompt after a tool result opens the thought channel, which the response must close.
        let call = ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap();
        let conversation = conversation
            .with_message(Message::new(Role::Assistant).with_tool_call(call))
            .with_message(Message::new(Role::Tool).with_tool_result(ToolResult::new("A")));
        let prompt = renderer.render_prompt(&conversation).unwrap();
        for response in ["Hm<turn|>", "Hm"] {
            assert!(matches!(
                parse(&prompt, response),
                Err(RendererError::MalformedResponse { message })
                    if message == "the thought channel at position 0 ends without `<channel|>`",
            ));
        }
        let (message, regions) = parse(&prompt, response).unwrap();
        assert_eq!(message, Message::new(Role::Assistant).with_reasoning("Hm").with_text("Yes"));
        assert_eq!(
            regions.entries(),
            &[(0..4, Region::Part { message: 0, part: 0 }), (4..7, Region::Part { message: 0, part: 1 })],
        );
        assert_resumed(&renderer, &conversation, &tokens(renderer.tokenizer(), response));
    }

    #[test]
    fn test_gemma_tool_call_new() {
        let mut reader = GemmaToolCall::new();
        assert_eq!(reader.push(ResponsePiece::Text("cal"), |_, _| panic!("the prefix is incomplete")), Ok(()));
        assert!(matches!(
            reader.push(ResponsePiece::Text("é"), |_, _| panic!("invalid prefix")),
            Err(RendererError::MalformedResponse { message }) if message == "the tool call does not start with `call:`",
        ));
    }

    #[test]
    fn test_gemma_tool_call_in_string() {
        let mut reader = GemmaToolCall::new();
        reader.push(ResponsePiece::Text("call:f{x:"), |_, _| {}).unwrap();
        reader.push(ResponsePiece::Marker(QUOTE), |_, _| {}).unwrap();
        assert!(reader.in_string());

        let mut content = String::new();
        reader
            .push(ResponsePiece::Text("{x}"), |piece, bytes| {
                let GemmaToolCallPiece::StringContent(text) = piece else { panic!("expected string content") };
                assert_eq!(bytes, 14..17);
                content.push_str(text);
            })
            .unwrap();
        assert_eq!(content, "{x}");
        reader.push(ResponsePiece::Marker(QUOTE), |_, _| {}).unwrap();
        assert!(!reader.in_string());
    }

    #[test]
    fn test_gemma_tool_call_pending() {
        let mut reader = GemmaToolCall::new();
        reader.push(ResponsePiece::Text("call:look"), |_, _| {}).unwrap();
        assert_eq!(reader.pending(), "look");
        reader.push(ResponsePiece::Text("up{x:1e"), |_, _| {}).unwrap();
        assert_eq!(reader.pending(), "1e");
        reader.push(ResponsePiece::Text("-2}"), |_, _| {}).unwrap();
        assert!(reader.pending().is_empty());
    }

    #[test]
    fn test_gemma_tool_call_push() {
        // The constructor starts with the literal `null`. Wait for the opening brace to establish the word.
        let input = "call:f{x:nullable{y: 1}}";
        let expected = [
            (GemmaToolCallPiece::Prefix, 0..5),
            (GemmaToolCallPiece::Name("f"), 5..6),
            (GemmaToolCallPiece::Delimiter('{'), 6..7),
            (GemmaToolCallPiece::Word("x"), 7..8),
            (GemmaToolCallPiece::Delimiter(':'), 8..9),
            (GemmaToolCallPiece::Word("nullable"), 9..17),
            (GemmaToolCallPiece::Delimiter('{'), 17..18),
            (GemmaToolCallPiece::Word("y"), 18..19),
            (GemmaToolCallPiece::Delimiter(':'), 19..20),
            (GemmaToolCallPiece::Whitespace(" "), 20..21),
            (GemmaToolCallPiece::Word("1"), 21..22),
            (GemmaToolCallPiece::Delimiter('}'), 22..23),
            (GemmaToolCallPiece::Delimiter('}'), 23..24),
        ];

        for split in 0..=input.len() {
            let mut reader = GemmaToolCall::new();
            let mut pieces = expected.iter();
            for text in [&input[..split], &input[split..]] {
                reader
                    .push(ResponsePiece::Text(text), |piece, bytes| assert_eq!(&(piece, bytes), pieces.next().unwrap()))
                    .unwrap();
            }
            assert_eq!(pieces.next(), None);
        }
    }

    #[test]
    fn test_gemma_tool_call_finish() {
        let mut reader = GemmaToolCall::new();
        reader.push(ResponsePiece::Text("call:f{x:Color.Red"), |_, _| {}).unwrap();
        let mut word = None;
        reader
            .finish(|piece, bytes| {
                assert_eq!(piece, GemmaToolCallPiece::Word("Color.Red"));
                word = Some(bytes);
            })
            .unwrap();
        assert_eq!(word, Some(9..18));
    }

    #[test]
    fn test_gemma_response_format() {
        let arguments = "{é:<|\"|>q {q}: \"é\"<|\"|>,q:[1,{q:true}]}";
        let call = JsonValue::parse(r#"{"é": "q {q}: \"é\"", "q": [1, {"q": true}]}"#).unwrap();
        let call = ToolCall::new("q", call).unwrap();
        let message = Message::new(Role::Assistant)
            .with_reasoning("\né\n\nq\n")
            .with_text("q\n")
            .with_tool_call(call.clone())
            .with_tool_call(call)
            .with_text("é");
        let call_deltas = [
            ToolCallDelta::Name("q".to_string()),
            ToolCallDelta::Argument("é".to_string()),
            ToolCallDelta::Value(ValueDelta::StringStart),
            ToolCallDelta::Value(ValueDelta::StringContent("q {q}: \"é\"".to_string())),
            ToolCallDelta::Value(ValueDelta::StringEnd),
            ToolCallDelta::Argument("q".to_string()),
            ToolCallDelta::Value(ValueDelta::ArrayStart),
            ToolCallDelta::Value(ValueDelta::Number("1".to_string())),
            ToolCallDelta::Value(ValueDelta::ObjectStart),
            ToolCallDelta::Value(ValueDelta::Key("q".to_string())),
            ToolCallDelta::Value(ValueDelta::Boolean(true)),
            ToolCallDelta::Value(ValueDelta::ObjectEnd),
            ToolCallDelta::Value(ValueDelta::ArrayEnd),
        ];
        let rest = format!(
            "\né\n\nq\n\n<channel|>q\n<|tool_call>call:q{arguments}<tool_call|>\
            <|tool_call>call:q{arguments}<tool_call|>é<turn|>",
        );

        // Either the response or the prompt opens the thought channel.
        let tokenizer = TestTokenizer::new(&SPECIAL_TOKENS);
        let response = format!("<|channel>thought\n{rest}");
        assert_streamed(&tokenizer, GemmaResponseFormat::default(), &response, &message, &call_deltas);
        assert_streamed(&tokenizer, GemmaResponseFormat::new(true), &rest, &message, &call_deltas);

        // In text, only the end of a string is a marker inside that string.
        let response = "<|tool_call>call:q{q:<|\"|><turn|><tool_call|><|\"|>}<tool_call|><turn|>";
        let arguments = JsonValue::parse(r#"{"q": "<turn|><tool_call|>"}"#).unwrap();
        let message = Message::new(Role::Assistant).with_tool_call(ToolCall::new("q", arguments).unwrap());
        let parser = ResponseTextParser::new(GemmaResponseFormat::default());
        assert_eq!(final_message(&parser.finish(response).unwrap()), message);

        // Only `<channel|>` shows that the last newline is not part of the reasoning.
        let parser = ResponseTextParser::new(GemmaResponseFormat::new(true));
        let message = Message::new(Role::Assistant).with_reasoning("q\n").with_is_complete(false);
        assert_eq!(final_message(&parser.finish("q\n").unwrap()), message);

        // A wrong start of a tool call is an error as soon as it arrives.
        let mut parser = ResponseTextParser::new(GemmaResponseFormat::default());
        assert!(parser.process("<|tool_call>ca").is_ok());
        assert!(matches!(
            parser.process("q"),
            Err(RendererError::MalformedResponse { message })
                if message == "the tool call at position 0 does not start with `call:`",
        ));
    }

    #[test]
    fn test_gemma_response_format_process() {
        let mut parser = ResponseTextParser::new(GemmaResponseFormat::default());
        let prefix = r#"<|tool_call>call:write_preamble{language:<|"|>American English<|"|>,text:<|"|>Checking"#;
        let language = ValueDelta::StringContent("American English".to_string());
        assert_eq!(
            parser.process(prefix).unwrap(),
            [
                ResponseDelta::PartStart(ResponsePartKind::ToolCall),
                ResponseDelta::ToolCall(ToolCallDelta::Name("write_preamble".to_string())),
                ResponseDelta::ToolCall(ToolCallDelta::Argument("language".to_string())),
                ResponseDelta::ToolCall(ToolCallDelta::Value(ValueDelta::StringStart)),
                ResponseDelta::ToolCall(ToolCallDelta::Value(language)),
                ResponseDelta::ToolCall(ToolCallDelta::Value(ValueDelta::StringEnd)),
                ResponseDelta::ToolCall(ToolCallDelta::Argument("text".to_string())),
                ResponseDelta::ToolCall(ToolCallDelta::Value(ValueDelta::StringStart)),
                ResponseDelta::ToolCall(ToolCallDelta::Value(ValueDelta::StringContent("Checking".to_string()))),
            ],
        );
        assert_eq!(
            parser.process(r#" now.<|"|>}<tool_call|>"#).unwrap(),
            [
                ResponseDelta::ToolCall(ToolCallDelta::Value(ValueDelta::StringContent(" now.".to_string()))),
                ResponseDelta::ToolCall(ToolCallDelta::Value(ValueDelta::StringEnd)),
                ResponseDelta::PartEnd,
            ],
        );
        assert_eq!(
            parser.finish("<|tool_call>call:add{x:40,y:2}<tool_call|><|tool_response>").unwrap(),
            [
                ResponseDelta::PartStart(ResponsePartKind::ToolCall),
                ResponseDelta::ToolCall(ToolCallDelta::Name("add".to_string())),
                ResponseDelta::ToolCall(ToolCallDelta::Argument("x".to_string())),
                ResponseDelta::ToolCall(ToolCallDelta::Value(ValueDelta::Number("40".to_string()))),
                ResponseDelta::ToolCall(ToolCallDelta::Argument("y".to_string())),
                ResponseDelta::ToolCall(ToolCallDelta::Value(ValueDelta::Number("2".to_string()))),
                ResponseDelta::PartEnd,
                ResponseDelta::End(ResponseEnd::Stop),
            ],
        );
    }

    #[test]
    fn test_gemma_response_format_process_nested_keys() {
        let mut parser = ResponseTextParser::new(GemmaResponseFormat::default());
        assert_eq!(
            parser.process("<|tool_call>call:f{x:{null").unwrap(),
            [
                ResponseDelta::PartStart(ResponsePartKind::ToolCall),
                ResponseDelta::ToolCall(ToolCallDelta::Name("f".to_string())),
                ResponseDelta::ToolCall(ToolCallDelta::Argument("x".to_string())),
                ResponseDelta::ToolCall(ToolCallDelta::Value(ValueDelta::ObjectStart)),
            ],
        );
        assert_eq!(
            parser.process("able:null").unwrap(),
            [ResponseDelta::ToolCall(ToolCallDelta::Value(ValueDelta::Key("nullable".to_string())))],
        );
        assert_eq!(
            parser.process("}}").unwrap(),
            [
                ResponseDelta::ToolCall(ToolCallDelta::Value(ValueDelta::Null)),
                ResponseDelta::ToolCall(ToolCallDelta::Value(ValueDelta::ObjectEnd)),
            ],
        );
        assert_eq!(parser.process("<tool_call|>").unwrap(), [ResponseDelta::PartEnd]);
    }

    #[test]
    fn test_gemma_response_format_process_quoted_markers() {
        let tokenizer = TestTokenizer::new(&SPECIAL_TOKENS);
        let parser = ResponseParser::new(&tokenizer, GemmaResponseFormat::default(), &[]).unwrap();
        let mut response = tokens(&tokenizer, r#"<|tool_call>call:f{x:<|"|>"#);

        // Only an actual special token ends the string. The ordinary bytes of its spelling belong to the value.
        response.extend(QUOTE.bytes().map(TokenId::from));
        response.extend(tokens(&tokenizer, r#"<|"|>}<tool_call|><turn|>"#));
        let arguments = JsonValue::Object(vec![("x".to_string(), JsonValue::String(QUOTE.to_string()))]);
        let message = Message::new(Role::Assistant).with_tool_call(ToolCall::new("f", arguments).unwrap());
        assert_eq!(final_message(&parser.finish(&response).unwrap()), message);
    }

    #[allow(clippy::single_range_in_vec_init)]
    #[test]
    fn test_gemma_response_format_process_origins() {
        let response = r#"<|tool_call>call:lookup{city:<|"|>é<|"|>,zip:123}<tool_call|><|tool_response>"#;
        for split in (0..=response.len()).filter(|index| response.is_char_boundary(*index)) {
            let parser = ResponseTextParser::new(GemmaResponseFormat::default());
            let mut origins = None;
            let mut content = None;
            let mut stream = parser.with_content_alignment(&mut origins, &mut content);
            stream.process(&response[..split]).unwrap();
            stream.finish(&response[split..]).unwrap();

            // The colon and closing brace commit the preceding fields without contributing to their values.
            let origins = origins.unwrap();
            let ranges = [0..12, 17..23, 24..28, 29..34, 34..36, 36..41, 42..45, 46..49, 50..62, 62..78];
            assert_eq!(origins.target_extent(), ranges.len());
            for (delta, range) in ranges.into_iter().enumerate() {
                assert_eq!(origins.sources(&[delta..delta + 1]), Ok(vec![range]));
            }
            assert_eq!(content.unwrap().sources(&[0..2]), Ok(vec![34..36]));
        }
    }

    #[test]
    fn test_gemma_response_format_process_argument_annotations() {
        let prefix = "東京<|tool_call>call:f";
        let arguments = r#"{note:<|"|>a\b, "c"<|"|>,x:-1.20e+4}"#;
        let response = format!("{prefix}{arguments}<tool_call|><|tool_response>");
        let range = prefix.len()..prefix.len() + arguments.len();
        let expected = [(range, ToolCallArguments::new(1, ArgumentSyntax::Native))];

        // The function name and the opening brace arrive in the same piece.
        let mut annotations = None;
        let parser = ResponseTextParser::new(GemmaResponseFormat::default());
        parser.with_argument_annotations(&mut annotations).finish(&response).unwrap();
        assert_eq!(annotations.unwrap().entries(), &expected);

        // Splitting the preceding characters across tokens preserves the same byte positions.
        let tokenizer = TestTokenizer::new(&SPECIAL_TOKENS);
        let parser = ResponseParser::new(&tokenizer, GemmaResponseFormat::default(), &[]).unwrap();
        let mut annotations = None;
        let mut stream = parser.with_argument_annotations(&mut annotations);
        for token in tokens(&tokenizer, &response) {
            stream.process(&[token]).unwrap();
        }
        stream.finish(&[]).unwrap();
        assert_eq!(annotations.unwrap().entries(), &expected);
    }

    #[test]
    fn test_gemma_response_format_process_invalid_quoted_key() {
        // The malformed key occupies six JSON bytes, including the escaped backslashes and quotes.
        let mut parser = ResponseTextParser::new(GemmaResponseFormat::default());
        assert!(matches!(
            parser.process(r#"<|tool_call>call:f{<|"|>\\<|"|>,x:1}<tool_call|>"#),
            Err(RendererError::MalformedResponse { message })
                if message == "the arguments of the tool call at position 0 are not valid: invalid JSON: unexpected \
                character at byte 7",
        ));
    }

    #[test]
    fn test_gemma_response_format_process_depth() {
        // The outer argument object consumes one of the 128 available levels.
        let parse = |depth| {
            let arguments = format!("{{x:{}0{}}}", "[".repeat(depth), "]".repeat(depth));
            let parser = ResponseTextParser::new(GemmaResponseFormat::default());
            parser.finish(&format!("<|tool_call>call:f{arguments}<tool_call|><turn|>"))
        };
        assert!(final_message(&parse(127).unwrap()).is_complete());
        assert!(matches!(
            parse(128),
            Err(RendererError::MalformedResponse { message })
                if message == "the arguments of the tool call at position 0 are not valid: invalid JSON: nesting exceeds \
                128 levels at byte 132",
        ));
    }

    #[allow(clippy::single_range_in_vec_init)]
    #[test]
    fn test_gemma_response_format_finish() {
        let mut origins = None;
        let parser = ResponseTextParser::new(GemmaResponseFormat::default()).with_alignment(&mut origins);
        assert_eq!(
            parser.finish("<|tool_call>call:look<|to").unwrap(),
            [
                ResponseDelta::PartStart(ResponsePartKind::ToolCall),
                ResponseDelta::End(ResponseEnd::Interrupted { tool_name: Some("look".to_string()) }),
            ],
        );
        assert_eq!(origins.unwrap().sources(&[1..2]), Ok(vec![17..21]));

        // A possible closing delimiter is neither content nor permission to execute the call.
        for end in 0..QUOTE.len() {
            let response = format!("Hi<|tool_call>call:f{{x:{QUOTE}Checking{}", &QUOTE[..end]);
            let parser = ResponseTextParser::new(GemmaResponseFormat::default());
            let deltas = parser.finish(&response).unwrap();
            assert_eq!(
                deltas[deltas.len() - 2..],
                [
                    ResponseDelta::ToolCall(ToolCallDelta::Value(ValueDelta::StringContent("Checking".to_string()))),
                    ResponseDelta::End(ResponseEnd::Interrupted { tool_name: None }),
                ],
            );
            assert_eq!(final_message(&deltas), Message::text(Role::Assistant, "Hi").with_is_complete(false));
        }
    }
}
