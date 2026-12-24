//! [`Gemma4Renderer`] renders conversations for instruction-tuned Gemma 4 models. Select the [`Gemma4Template`] of the
//! checkpoint when constructing the renderer. Base checkpoints consume plain prompts.

use std::borrow::Cow;
use std::collections::HashMap;

use serde_json::to_string;

use crate::renderers::json::{JsonFormat, JsonValue};
use crate::renderers::{
    AnnotatedConversation, ContentPart, Conversation, MediaKind, Message, Messages, ReasoningEffort, Region,
    RenderedConversation, RenderedConversationBuilder, Renderer, RendererError, Role, Tool, ToolCall, is_special_token,
    special_token, tokens_before_stop_token, validate_message_fields,
};
use crate::{Annotations, Processed, SpecialTokenDecoding, TokenId, Tokenizer, Tokens};

// TODO(eaplatanios): Review this module.

/// String delimiter in tool declarations, calls and results.
const QUOTE: &str = "<|\"|>";

/// Instruction-tuned [Gemma 4 release](https://huggingface.co/collections/google/gemma-4) whose chat template a
/// [`Gemma4Renderer`] implements. The releases differ in the generation prompt, in whether they accept audio and in
/// their context length.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Gemma4Template {
    /// E2B, which accepts audio and adds no thought channel to the generation prompt.
    E2B,

    /// E4B, which accepts audio and adds no thought channel to the generation prompt.
    E4B,

    /// 12B Unified, which accepts audio.
    Unified12B,

    /// 26B-A4B, which rejects audio.
    Moe26BA4B,

    /// 31B, which rejects audio.
    Dense31B,
}

impl Gemma4Template {
    /// Returns the maximum context length of the release in tokens.
    #[inline]
    pub fn maximum_sequence_length(self) -> usize {
        match self {
            Self::E2B | Self::E4B => 131_072,
            Self::Unified12B | Self::Moe26BA4B | Self::Dense31B => 262_144,
        }
    }
}

/// [`Renderer`] for instruction-tuned Gemma 4 models, including tool declarations, calls and responses. It implements
/// the [chat template] of revision `68abe48010cb` (2026-07-15) of `google/gemma-4-31b-it`, which the Unified 12B and
/// 26B-A4B releases share. Use [`Renderer::render`] for completed turns and [`Renderer::render_prompt`] for the context
/// immediately before sampling.
///
/// [chat template]: https://huggingface.co/google/gemma-4-31B-it/blob/68abe48010cb/chat_template.jinja
///
/// The generation prompt supplies the model header except after tool calls, where it appends nothing or opens only the
/// thought channel if the calls have results and thinking is enabled. This rule also applies when the assistant
/// supplied text alongside calls and the template closed the turn after that text. [`Gemma4Template::E2B`] and
/// [`Gemma4Template::E4B`] omit the empty thought channel that the larger models append to the header when thinking is
/// disabled.
///
/// Thinking is disabled by default. Set [`ReasoningEffort::Named`] to `enabled` to insert the thinking instruction or
/// `none` to disable it. The template retains separate reasoning only for assistant messages after the last user
/// message, and [`Self::with_preserve_reasoning`] also retains it for earlier tool calls.
///
/// The supervision mask marks model output, including the stop token. Turn headers, observations, media features and
/// newlines after completed turns are context. A video occupies one timestamped span per sampled frame. Audio is
/// supported on E2B, E4B and Unified 12B. Supply counts from the corresponding processor before rendering.
///
/// Tool declarations use typed parameter schemas. Tool results use text content in a [`Role::Tool`] message after the
/// corresponding assistant call. For parallel calls, identify each result with [`Message::with_tool_call_id`] matching
/// a unique [`ToolCall::with_id`]. The literal string delimiter `<|"|>` cannot be escaped in a tool payload, and a
/// `null` argument is spelled as in JSON. Consecutive assistant messages, with the tool results between them, form one
/// model turn that only the last of them ends. That turn stays open if it ends with tool results and no content at the
/// end of the conversation.
///
/// # Sampled Tokens
///
/// An assistant message with [sampled tokens](Message::with_sampled_tokens) is the context that
/// [`Renderer::render_prompt`] appends for the messages before it, followed by its tokens. They take the place of its
/// thought channel, tool calls and content, including the stop token, which decides what follows them.
///
///   - After `<|tool_response>`, the sampled marker starts the first result. Give each result a non-empty
///     [name](Message::with_name) or a [call identifier](Message::with_tool_call_id) matching one unique call of the
///     sampled assistant message. Alternatively, omit both fields from all results and supply one result per call, in
///     order. This works with the message returned by [`Renderer::parse`], whose tool calls have no identifiers.
///   - After `<turn|>`, the renderer appends the newline that follows a completed turn as context.
///   - After `<eos>`, no message can follow and no prompt can be rendered.
///   - If sampling ended before a stop token and another message follows, the renderer appends `<turn|>` and a newline
///     as context, after a `<channel|>` if the sampled tokens end inside the thought channel. Neither a prompt nor
///     other sampled tokens can follow such tokens directly.
///
/// Sampled tokens keep their thought channel in the context of later turns, unlike the reasoning of the other assistant
/// messages. A later user message removes that reasoning, which changes the tokens before any sampled tokens that
/// follow it. Keep the sampled tokens of every response of a conversation so that its prompts extend one another.
///
/// # Parsing
///
/// Use [`Self::parse_response`] with the generation prompt to parse one sampled response, with or without a final stop
/// token. The prompt can open a thought channel after tool results. Without the prompt, [`Renderer::parse`] recognizes
/// reasoning before a lone `<channel|>` but cannot distinguish an unfinished thought from visible text if the model
/// never closes that channel. Both functions recognize Gemma's unquoted argument keys and reject incomplete calls.
#[derive(Clone, Debug)]
pub struct Gemma4Renderer<T: Tokenizer> {
    /// Tokenizer for the instruction-tuned checkpoint.
    tokenizer: T,

    /// Release whose template, modalities and context length apply.
    template: Gemma4Template,

    /// Whether the reasoning of tool calls before the last user message is rendered.
    preserve_reasoning: bool,

    /// Identifiers of the special tokens of the format.
    special_tokens: Gemma4SpecialTokens,

    /// End of sequence, end of turn and start of tool response, in generation configuration order.
    stop_tokens: [TokenId; 3],
}

impl<T: Tokenizer> Gemma4Renderer<T> {
    /// Creates a [`Gemma4Renderer`] without preserved reasoning for the instruction-tuned release `template` that uses
    /// `tokenizer`, which must have all the special tokens of the format.
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::MissingSpecialToken`] if the tokenizer lacks a required special token.
    pub fn new(tokenizer: T, template: Gemma4Template) -> Result<Self, RendererError> {
        let special_tokens = Gemma4SpecialTokens {
            sequence_start: special_token(&tokenizer, "<bos>")?,
            sequence_end: special_token(&tokenizer, "<eos>")?,
            turn_start: special_token(&tokenizer, "<|turn>")?,
            turn_end: special_token(&tokenizer, "<turn|>")?,
            think: special_token(&tokenizer, "<|think|>")?,
            channel_start: special_token(&tokenizer, "<|channel>")?,
            channel_end: special_token(&tokenizer, "<channel|>")?,
            tool_start: special_token(&tokenizer, "<|tool>")?,
            tool_end: special_token(&tokenizer, "<tool|>")?,
            tool_call_start: special_token(&tokenizer, "<|tool_call>")?,
            tool_call_end: special_token(&tokenizer, "<tool_call|>")?,
            tool_response_start: special_token(&tokenizer, "<|tool_response>")?,
            tool_response_end: special_token(&tokenizer, "<tool_response|>")?,
            quote: special_token(&tokenizer, QUOTE)?,
            image_start: special_token(&tokenizer, "<|image>")?,
            image_placeholder: special_token(&tokenizer, "<|image|>")?,
            image_end: special_token(&tokenizer, "<image|>")?,
            video_placeholder: special_token(&tokenizer, "<|video|>")?,
            audio_start: special_token(&tokenizer, "<|audio>")?,
            audio_placeholder: special_token(&tokenizer, "<|audio|>")?,
            audio_end: special_token(&tokenizer, "<audio|>")?,
        };
        let stop_tokens = [special_tokens.sequence_end, special_tokens.turn_end, special_tokens.tool_response_start];

        Ok(Self { tokenizer, template, preserve_reasoning: false, special_tokens, stop_tokens })
    }

    /// Returns this renderer with `preserve_reasoning`, which determines whether the reasoning of tool calls before the
    /// last user message is rendered, like the `preserve_thinking` option of the chat template. When it is `false`, as
    /// by default, that reasoning is dropped.
    pub fn with_preserve_reasoning(mut self, preserve_reasoning: bool) -> Self {
        self.preserve_reasoning = preserve_reasoning;
        self
    }

    /// Returns the tokenizer used for prompt fragments and sampled text.
    #[inline]
    pub fn tokenizer(&self) -> &T {
        &self.tokenizer
    }

    /// Returns the release whose conversation format this renderer implements.
    #[inline]
    pub fn template(&self) -> Gemma4Template {
        self.template
    }

    /// Returns whether the renderer keeps the reasoning of tool calls before the last user message.
    #[inline]
    pub fn preserve_reasoning(&self) -> bool {
        self.preserve_reasoning
    }

    /// Parses the `tokens` sampled from the `prompt` returned by [`Renderer::render_prompt`]. If the prompt opened the
    /// thought channel, the response must close it before supplying visible text or tool calls.
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::MalformedResponse`] for an incomplete channel, an invalid tool call or unexpected
    /// control tokens, and [`RendererError::Tokenizer`] if the tokenizer cannot decode the response.
    pub fn parse_response(&self, prompt: &RenderedConversation, tokens: &[TokenId]) -> Result<Message, RendererError> {
        Ok(self.parse_response_with_regions(prompt, tokens)?.0)
    }

    /// Parses `tokens` like [`Self::parse_response`] and labels them like [`Renderer::parse_with_regions`].
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::parse_response`].
    pub fn parse_response_with_regions(
        &self,
        prompt: &RenderedConversation,
        tokens: &[TokenId],
    ) -> Result<(Message, Annotations<Tokens, Region>), RendererError> {
        let last_control = prompt.tokens().iter().rev().find(|&&token| is_special_token(&self.tokenizer, token));
        self.parse_message(tokens, last_control == Some(&self.special_tokens.channel_start))
    }

    /// Appends the turns of `conversation` to `rendering`, followed by the generation prefix if `prompt` is `true`. A
    /// prompt cannot follow sampled tokens that end the conversation or that end without a stop token.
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

        rendering.push_tokens(&[special_tokens.sequence_start])?;

        let messages = conversation.messages();
        let mut index = 0;
        let system = messages.first().filter(|message| message.role() == Role::System);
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
                validate_message_fields(system)?;
                rendering.add_message(index);
                self.render_content(rendering, system, index)?;
                index += 1;
            }

            for (tool_index, tool) in conversation.tools().iter().enumerate() {
                rendering.begin_region(Region::ToolDeclaration { tool: tool_index });
                rendering.push_tokens(&[special_tokens.tool_start])?;
                self.render_payload(rendering, &format_tool_declaration(tool)?, None)?;
                rendering.push_tokens(&[special_tokens.tool_end])?;
                rendering.end_region();
            }
            self.render_turn_end(rendering)?;
        }

        // A tool call, its results and the model continuation share a single turn header.
        let last_user = messages.iter().rposition(|message| message.role() == Role::User);
        let mut state = TurnState::Closed;

        // The template output is encoded as a whole, so a fragment stays open until a special token follows it, which
        // lets merges cross message boundaries. No fragment mixes context and supervised text, so each token has a
        // single supervision value. A user turn is all context, the text of consecutive assistant messages is all
        // supervised, and a model header is encoded alone, which also lets it end the prompt before sampling.
        while let Some(message) = messages.get(index) {
            if state == TurnState::Ended {
                return Err(RendererError::InvalidConversation {
                    message: format!(
                        "the `{}` message at index {index} follows sampled tokens that end the conversation with \
                        `<eos>`",
                        message.role(),
                    ),
                });
            }
            validate_message_fields(message)?;

            if let Some(tokens) = message.sampled_tokens() {
                if state == TurnState::Unfinished {
                    return Err(RendererError::InvalidConversation {
                        message: format!(
                            "the sampled tokens of the `assistant` message at index {index} follow sampled tokens that \
                            do not end with a stop token",
                        ),
                    });
                }

                // Sampled tokens always start at the end of the prompt for the preceding messages.
                let channel_open = self.render_generation_prefix(rendering, state, thinking)?;
                (index, state) = self.render_sampled_turn(rendering, messages, index, tokens, channel_open)?;
                continue;
            }

            let is_assistant = match message.role() {
                Role::User => false,
                Role::Assistant => true,
                Role::System | Role::Tool => {
                    return Err(RendererError::InvalidConversation {
                        message: format!("unexpected `{}` turn at index {index}", message.role()),
                    });
                }
            };

            let continuing = matches!(state, TurnState::Continuing | TurnState::ToolCall | TurnState::ToolResponse);
            if !is_assistant || !continuing {
                rendering.begin_turn();
                rendering.push_tokens(&[special_tokens.turn_start])?;
                if is_assistant {
                    rendering.push_text("model\n", None);
                    rendering.end_fragment()?;
                } else {
                    rendering.push_text("user\n", None);
                }
            }

            rendering.add_message(index);
            rendering.set_supervised(is_assistant);
            let calls = message.tool_calls();
            let reasoning = message.reasoning().filter(|reasoning| {
                !reasoning.is_empty()
                    && (last_user.is_none_or(|last| index > last) || (self.preserve_reasoning && !calls.is_empty()))
            });
            if let Some(reasoning) = reasoning {
                rendering.begin_region(Region::Reasoning { message: index });
                rendering.push_tokens(&[special_tokens.channel_start])?;
                rendering.push_text("thought\n", None);
                rendering.push_text(reasoning, Some(index));
                rendering.push_text("\n", None);
                rendering.push_tokens(&[special_tokens.channel_end])?;
                rendering.end_region();
            }

            for (call_index, call) in calls.iter().enumerate() {
                // Earlier text can still be open. Encode it first, so that its errors precede those of the call.
                rendering.end_fragment()?;
                validate_name(call.name())?;
                rendering.begin_region(Region::ToolCall { message: index, call: call_index });
                rendering.push_tokens(&[special_tokens.tool_call_start])?;
                let mut arguments = String::new();
                write_argument(call.arguments(), false, &mut arguments)?;
                rendering.push_text("call:", None);
                rendering.push_text(call.name(), Some(index));
                self.render_payload(rendering, &arguments, Some(index))?;
                rendering.push_tokens(&[special_tokens.tool_call_end])?;
                rendering.end_region();
            }

            let next_index =
                if calls.is_empty() { index + 1 } else { self.render_tool_results(rendering, messages, index)? };
            rendering.set_supervised(is_assistant);
            let has_content = self.render_content(rendering, message, index)?;
            let has_tool_responses = next_index > index + 1;
            index = next_index;

            // Consecutive authored assistant messages share a turn. A sampled response instead requires the exact
            // prefix of a prompt ending here, so ignore it when deciding whether to close the current turn.
            let next_role = messages.get(index).filter(|next| next.sampled_tokens().is_none()).map(Message::role);
            if !calls.is_empty() && !has_tool_responses {
                rendering.push_tokens(&[special_tokens.tool_response_start])?;
                state = TurnState::ToolCall;
            } else if is_assistant && next_role == Some(Role::Assistant) {
                state = TurnState::Continuing;
            } else {
                if !has_tool_responses || has_content || next_role.is_some() {
                    self.render_turn_end(rendering)?;
                }

                // The release selects the generation prefix from the last block type even if assistant text after the
                // tool results closed the turn.
                state = if has_tool_responses { TurnState::ToolResponse } else { TurnState::Closed };
            }
            rendering.set_supervised(false);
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
            rendering.begin_region(Region::GenerationPrefix);
            self.render_generation_prefix(rendering, state, thinking)?;
            rendering.end_region();
        }

        Ok(())
    }

    /// Renders the response sampled at `index` and its tool results, returning the index of the next message and the
    /// state of the turn. The generation prefix may already have opened the thought channel.
    fn render_sampled_turn(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        messages: &[Message],
        index: usize,
        tokens: &[TokenId],
        channel_open: bool,
    ) -> Result<(usize, TurnState), RendererError> {
        let special_tokens = &self.special_tokens;
        rendering.add_message(index);
        let stop = rendering.push_sampled_tokens(tokens, &self.stop_tokens, index)?;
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
            let channel_open = match tokens.iter().rev().find(|token| channel.contains(token)) {
                Some(token) => *token == special_tokens.channel_start,
                None => channel_open,
            };
            if channel_open {
                rendering.push_tokens(&[special_tokens.channel_end])?;
            }
            self.render_turn_end(rendering)?;
        }
        Ok((next, TurnState::Unfinished))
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
        rendering.set_supervised(false);
        rendering.push_text("\n", None);
        rendering.end_fragment()
    }

    /// Appends the generation prefix for `state` and returns whether the prompt opens the thought channel.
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
            if !thinking && !matches!(self.template, Gemma4Template::E2B | Gemma4Template::E4B) {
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
        for (part_index, part) in message.content().iter().enumerate() {
            let region = Region::Content { message: index, part: part_index };
            match part {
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
                    rendering.push_content(text, index, part_index);
                    has_content |= !text.is_empty();

                    // System text in a list gets a trailing space even if the list has only one part.
                    if message.role() == Role::System && message.string_content().is_none() {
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
                ContentPart::Audio { token_count } => {
                    if matches!(self.template, Gemma4Template::Dense31B | Gemma4Template::Moe26BA4B) {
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
                ContentPart::Video { token_count, timestamps } => {
                    if timestamps.is_empty() || !timestamps.is_sorted() {
                        return Err(RendererError::InvalidConversation {
                            message: "video timestamps must be non-empty and in presentation order".to_string(),
                        });
                    }

                    rendering.begin_region(region);
                    for (frame, &seconds) in timestamps.iter().enumerate() {
                        let separator = if frame == 0 { "" } else { " " };
                        rendering.push_text(&format!("{separator}{:02}:{:02} ", seconds / 60, seconds % 60), None);
                        rendering.push_tokens(&[special_tokens.image_start])?;
                        rendering.push_media(
                            MediaKind::Video,
                            special_tokens.video_placeholder,
                            *token_count,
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

    /// Renders the consecutive tool results of the assistant message at `index` and returns the index after them.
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

        // Parsed calls have no identifiers. Positions are reliable only when all results are anonymous and ordered.
        let results = &messages[start..start + count];
        let calls = messages[index].tool_calls();
        let sampled = messages[index].sampled_tokens().is_some();
        let positional = sampled
            && count == calls.len()
            && results
                .iter()
                .all(|result| result.name().is_none_or(str::is_empty) && result.tool_call_id().is_none());

        let mut names = None;
        for (position, result) in results.iter().enumerate() {
            validate_message_fields(result)?;
            let result_index = start + position;
            let name = result.name().filter(|name| !name.is_empty());
            let id = result.tool_call_id();

            // The name of the function comes from the message with the call or from the result itself.
            let (function, source) = if positional {
                (calls[position].name(), Some(index))
            } else if !sampled && let [call] = calls {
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
                // Build the index only when a result uses an identifier. Duplicate identifiers are ambiguous, and
                // removing a match prevents two results from claiming the same call.
                let names = names.get_or_insert_with(|| {
                    let mut by_id = HashMap::new();
                    for call in calls {
                        if let Some(id) = call.id() {
                            by_id.entry(id).and_modify(|name| *name = None).or_insert(Some(call.name()));
                        }
                    }
                    by_id
                });
                let function = id.and_then(|id| names.remove(id)).flatten();
                let function = function.ok_or_else(|| RendererError::InvalidConversation {
                    message: format!("the `tool` message at index {result_index} does not identify a unique call"),
                })?;
                (function, Some(index))
            };

            // Sampling stops at the first marker. Only authored calls still need that marker, and later markers belong
            // to the observations.
            rendering.add_message(result_index);
            rendering.begin_region(Region::ToolResult { message: result_index });
            if !sampled || position != 0 {
                rendering.push_tokens(&[self.special_tokens.tool_response_start])?;
            }
            rendering.set_supervised(false);
            self.render_named_response(rendering, function, source, result, result_index)?;
            rendering.end_region();
        }

        Ok(start + count)
    }

    /// Appends `response`, which holds the result of a call of the function `name`, to `rendering`.
    ///
    /// # Parameters
    ///
    ///   - `rendering`: Conversation under construction.
    ///   - `name`: Name of the function.
    ///   - `source`: Index of the message that supplied `name`, or [`None`] if the format generated it.
    ///   - `response`: Tool message with the result.
    ///   - `index`: Index of `response`.
    fn render_named_response(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        name: &str,
        source: Option<usize>,
        response: &Message,
        index: usize,
    ) -> Result<(), RendererError> {
        validate_name(name)?;
        let mut texts = Vec::new();
        for part in response.content() {
            let ContentPart::Text(value) = part else {
                return Err(RendererError::InvalidConversation { message: "tool results require text".to_string() });
            };
            texts.push(value.as_str());
        }

        // Adjacent parts are encoded together, so a delimiter can start in one part and end in the next.
        validate_quoted(&texts.concat())?;

        rendering.push_text("response:", None);
        rendering.push_text(name, source);
        rendering.push_text("{value:", None);
        rendering.push_tokens(&[self.special_tokens.quote])?;
        for (part, text) in texts.into_iter().enumerate() {
            rendering.push_content(text, index, part);
        }
        rendering.push_tokens(&[self.special_tokens.quote])?;
        rendering.push_text("}", None);
        rendering.push_tokens(&[self.special_tokens.tool_response_end])
    }

    /// Parses one response, requiring a closing marker if the prompt opened the thought channel.
    fn parse_message(
        &self,
        tokens: &[TokenId],
        starts_inside: bool,
    ) -> Result<(Message, Annotations<Tokens, Region>), RendererError> {
        let special_tokens = &self.special_tokens;
        let extent = tokens.len();
        let tokens = tokens_before_stop_token(&self.tokenizer, tokens, &self.stop_tokens)?;
        let mut message = Message::new(Role::Assistant);
        let mut regions = Vec::new();
        let mut position = 0;

        // Returns the position of the first `token` at or after `start`.
        let find = |token: TokenId, start: usize| {
            tokens[start..].iter().position(|&candidate| candidate == token).map(|offset| start + offset)
        };

        if starts_inside || tokens.first() == Some(&special_tokens.channel_start) {
            let start = if starts_inside { 0 } else { 1 };
            let end = find(special_tokens.channel_end, start).ok_or_else(|| RendererError::MalformedResponse {
                message: "unterminated thought channel".to_string(),
            })?;
            let channel = self.decode_text(&tokens[start..end])?;
            let thought = if starts_inside {
                channel.as_str()
            } else {
                channel.strip_prefix("thought\n").ok_or_else(|| RendererError::MalformedResponse {
                    message: "expected a `thought` channel".to_string(),
                })?
            };

            position = end + 1;
            if !thought.is_empty() {
                message = message.with_reasoning(thought.strip_suffix('\n').unwrap_or(thought));
                regions.push((0..position, Region::Reasoning { message: 0 }));
            }
        }

        while tokens.get(position) == Some(&special_tokens.tool_call_start) {
            let end = find(special_tokens.tool_call_end, position + 1)
                .ok_or_else(|| RendererError::MalformedResponse { message: "unterminated tool call".to_string() })?;
            let call = message.tool_calls().len();
            message = message.with_tool_call(self.parse_call(&tokens[position + 1..end])?);
            regions.push((position..end + 1, Region::ToolCall { message: 0, call }));
            position = end + 1;
        }

        if position < tokens.len() {
            message = message.with_content_part(ContentPart::Text(self.decode_text(&tokens[position..])?));
            regions.push((position..tokens.len(), Region::Content { message: 0, part: 0 }));
        }
        Ok(message.into_parsed(extent, regions))
    }

    /// Decodes sampled `tokens` as plain text, rejecting special tokens because they would change the interpretation of
    /// the message.
    fn decode_text(&self, tokens: &[TokenId]) -> Result<String, RendererError> {
        if tokens.iter().any(|&token| is_special_token(&self.tokenizer, token)) {
            return Err(RendererError::MalformedResponse {
                message: "unexpected control token in assistant text".to_string(),
            });
        }
        Ok(self.tokenizer.decode(tokens, SpecialTokenDecoding::Keep)?)
    }

    /// Parses the `tokens` of one sampled tool call into a [`ToolCall`]. The quote delimiters and bare keys of the call
    /// are converted to JSON, and [`JsonValue::parse`] validates its structure, numbers and nesting depth.
    fn parse_call(&self, tokens: &[TokenId]) -> Result<ToolCall, RendererError> {
        let mut parts = tokens.split(|&token| token == self.special_tokens.quote);
        let payload = self.decode_text(parts.next().unwrap())?;
        let Some((name, arguments)) = payload.strip_prefix("call:").and_then(|call| call.split_once('{')) else {
            return Err(RendererError::MalformedResponse { message: "expected a `call:name{...}` block".to_string() });
        };
        if validate_name(name).is_err() {
            return Err(RendererError::MalformedResponse { message: format!("invalid function name `{name}`") });
        }

        let mut json = String::from("{");
        let mut syntax = arguments.to_string();
        loop {
            if syntax.contains('"') {
                return Err(RendererError::MalformedResponse {
                    message: "expected a Gemma 4 string delimiter".to_string(),
                });
            }

            let mut start = 0;
            for (index, delimiter) in syntax.match_indices(['{', '}', '[', ']', ':', ',']).chain([(syntax.len(), "")]) {
                let word = syntax[start..index].trim();
                if delimiter == ":" {
                    if validate_name(word).is_err() {
                        return Err(RendererError::MalformedResponse {
                            message: format!("invalid argument name `{word}`"),
                        });
                    }
                    json.push_str(&to_string(word).unwrap());
                } else {
                    json.push_str(word);
                }
                json.push_str(delimiter);
                start = index + delimiter.len();
            }

            let Some(text) = parts.next() else { break };
            let Some(rest) = parts.next() else {
                return Err(RendererError::MalformedResponse { message: "unterminated tool string".to_string() });
            };
            json.push_str(&to_string(&self.decode_text(text)?).unwrap());
            syntax = self.decode_text(rest)?;
        }

        let arguments = JsonValue::parse(&json).map_err(|error| RendererError::MalformedResponse {
            message: format!("invalid tool arguments for `{name}`: {error}"),
        })?;
        ToolCall::new(name, arguments)
    }
}

impl<T: Tokenizer> Renderer for Gemma4Renderer<T> {
    #[inline]
    fn maximum_sequence_length(&self) -> usize {
        self.template.maximum_sequence_length()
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
        &self.stop_tokens
    }

    fn parse_with_regions(&self, tokens: &[TokenId]) -> Result<(Message, Annotations<Tokens, Region>), RendererError> {
        // Without a prompt, only a lone channel end identifies a response starting inside a thought.
        let starts_inside = !tokens.starts_with(&[self.special_tokens.channel_start])
            && tokens.contains(&self.special_tokens.channel_end);
        self.parse_message(tokens, starts_inside)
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

    /// Sampling stopped without a stop token.
    Unfinished,

    /// The model produced `<eos>`.
    Ended,
}

/// Identifiers of the special tokens of the Gemma 4 format.
#[derive(Copy, Clone, Debug)]
struct Gemma4SpecialTokens {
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

/// Checks a function name or an unquoted object key before embedding it in the tool grammar.
fn validate_name(name: &str) -> Result<(), RendererError> {
    if name.is_empty() || name.contains(['{', '}', '[', ']', ',', ':', '"', '\\']) || name.trim() != name {
        return Err(RendererError::InvalidConversation {
            message: format!("invalid Gemma 4 tool name or key `{name}`"),
        });
    }

    Ok(())
}

/// Formats a function declaration, preserving all explicit property names in its parameter schema.
fn format_tool_declaration(tool: &Tool) -> Result<String, RendererError> {
    validate_name(tool.name())?;
    let mut text = format!("declaration:{}{{description:", tool.name());
    write_quoted(tool.description(), &mut text)?;

    let parameters = tool.parameters();
    if parameters.is_truthy() {
        if let Some(key) = parameters.duplicate_key() {
            return Err(RendererError::InvalidConversation {
                message: format!("duplicate property `{key}` in the schema of `{}`", tool.name()),
            });
        }
        text.push_str(",parameters:");
        write_schema(parameters, true, &mut text)?;
    }
    text.push('}');
    Ok(text)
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

/// Checks that a tool string does not contain a literal delimiter, which has no escape in the template.
fn validate_quoted(value: &str) -> Result<(), RendererError> {
    if value.contains(QUOTE) {
        return Err(RendererError::InvalidConversation {
            message: format!("a Gemma 4 tool string cannot contain `{QUOTE}`"),
        });
    }
    Ok(())
}

/// Writes a quoted tool string.
fn write_quoted(value: &str, text: &mut String) -> Result<(), RendererError> {
    validate_quoted(value)?;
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

    use indoc::indoc;
    use pretty_assertions::assert_eq;
    use serde_json::json;

    use crate::renderers::Turn;
    use crate::renderers::tests::{
        CheckedRenderer, TestTokenizer, assert_labels, assert_origins, assert_parsed_regions, assert_response_regions,
        assert_sampled_response, rendered, supervised_tokens, tokens,
    };
    use crate::{HuggingFaceTokenizer, Projection};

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
    fn renderer(template: Gemma4Template) -> CheckedRenderer<Gemma4Renderer<TestTokenizer>> {
        CheckedRenderer(Gemma4Renderer::new(TestTokenizer::new(&SPECIAL_TOKENS), template).unwrap())
    }

    /// Loads the 31B-IT tokenizer shared by the release parity tests.
    fn release_renderer() -> CheckedRenderer<Gemma4Renderer<HuggingFaceTokenizer>> {
        let directory = var("RYFT_GEMMA_4_RELEASE_DIRECTORY").unwrap();
        let tokenizer = HuggingFaceTokenizer::from_file(Path::new(&directory).join("tokenizer.json")).unwrap();
        let renderer = Gemma4Renderer::new(tokenizer, Gemma4Template::Dense31B).unwrap();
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
            Message::text(Role::Assistant, "").with_reasoning("Find it.").with_tool_call(call),
            Message::text(Role::Tool, "Sunny!").with_tool_call_id("f"),
            Message::text(Role::Assistant, " Done. "),
        ])
        .with_tool(tool)
        .with_reasoning_effort(ReasoningEffort::Named("enabled".to_string()))
    }

    #[test]
    fn test_gemma_4_template_maximum_sequence_length() {
        assert_eq!(Gemma4Template::E2B.maximum_sequence_length(), 131_072);
        assert_eq!(Gemma4Template::E4B.maximum_sequence_length(), 131_072);
        assert_eq!(Gemma4Template::Unified12B.maximum_sequence_length(), 262_144);
        assert_eq!(Gemma4Template::Moe26BA4B.maximum_sequence_length(), 262_144);
        assert_eq!(Gemma4Template::Dense31B.maximum_sequence_length(), 262_144);
    }

    #[test]
    fn test_gemma_4_renderer_new() {
        let renderer = Gemma4Renderer::new(TestTokenizer::new(&SPECIAL_TOKENS), Gemma4Template::E2B).unwrap();
        assert_eq!(renderer.tokenizer().token_id("<audio|>"), Some(276));

        assert!(matches!(
            Gemma4Renderer::new(TestTokenizer::new(&["<bos>"]), Gemma4Template::E2B),
            Err(RendererError::MissingSpecialToken { token }) if token == "<eos>",
        ));
    }

    #[test]
    fn test_gemma_4_renderer_with_preserve_reasoning() {
        let renderer = CheckedRenderer(renderer(Gemma4Template::E2B).0.with_preserve_reasoning(true));
        let mut history = tool_conversation().messages().to_vec();
        history[3] = history[3].clone().with_reasoning("Answer.");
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
    fn test_gemma_4_renderer_tokenizer() {
        assert_eq!(renderer(Gemma4Template::Dense31B).tokenizer().token_id("<bos>"), Some(256));
    }

    #[test]
    fn test_gemma_4_renderer_template() {
        assert_eq!(renderer(Gemma4Template::Unified12B).template(), Gemma4Template::Unified12B);
    }

    #[test]
    fn test_gemma_4_renderer_preserve_reasoning() {
        let renderer = renderer(Gemma4Template::E2B);
        assert!(!renderer.preserve_reasoning());
        assert!(renderer.0.with_preserve_reasoning(true).preserve_reasoning());
    }

    #[test]
    fn test_gemma_4_renderer_parse_response() {
        let renderer = renderer(Gemma4Template::Dense31B);
        let tokenizer = renderer.tokenizer();
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")])
            .with_reasoning_effort(ReasoningEffort::Named("enabled".into()));

        // The same tokens are visible text in a fresh turn and an unfinished thought after a tool result.
        let prompt = renderer.render_prompt(&conversation).unwrap();
        let response = tokens(tokenizer, "Hm<turn|>");
        assert_eq!(renderer.parse_response(&prompt, &response), Ok(Message::text(Role::Assistant, "Hm")));

        let call = ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap();
        let conversation = conversation
            .with_message(Message::new(Role::Assistant).with_tool_call(call))
            .with_message(Message::text(Role::Tool, "A"));
        let prompt = renderer.render_prompt(&conversation).unwrap();
        assert!(matches!(
            renderer.parse_response(&prompt, &response),
            Err(RendererError::MalformedResponse { message }) if message == "unterminated thought channel",
        ));
        assert!(matches!(
            renderer.parse_response(&prompt, &response[..response.len() - 1]),
            Err(RendererError::MalformedResponse { message }) if message == "unterminated thought channel",
        ));
        assert_eq!(
            renderer.parse_response(&prompt, &tokens(tokenizer, "Hm\n<channel|>Yes<turn|>")),
            Ok(Message::text(Role::Assistant, "Yes").with_reasoning("Hm")),
        );
    }

    #[test]
    fn test_gemma_4_renderer_parse_response_with_regions() {
        // The end of a channel that the prompt did not open is malformed only with the prompt.
        let renderer = renderer(Gemma4Template::Dense31B);
        let prompt = renderer.render_prompt(&Conversation::new(vec![Message::text(Role::User, "Hi")])).unwrap();
        let mut tokens = self::tokens(renderer.tokenizer(), "Hm<channel|>Hi<turn|>");
        assert!(renderer.parse_with_regions(&tokens).is_ok());
        assert_eq!(
            renderer.parse_response_with_regions(&prompt, &tokens).map(|(message, _)| message),
            Err(RendererError::MalformedResponse { message: "unexpected control token in assistant text".to_string() }),
        );

        tokens.drain(..3);
        let (message, regions) = renderer.parse_response_with_regions(&prompt, &tokens).unwrap();
        assert_eq!(message, Message::text(Role::Assistant, "Hi"));
        assert_eq!(regions.entries(), &[(0..2, Region::Content { message: 0, part: 0 })]);

        // The prompt after a tool result opens the thought channel that the response closes.
        let call = ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap();
        let conversation = Conversation::new(vec![
            Message::text(Role::User, "Hi"),
            Message::new(Role::Assistant).with_tool_call(call),
            Message::text(Role::Tool, "A"),
        ])
        .with_reasoning_effort(ReasoningEffort::Named("enabled".into()));
        let prompt = renderer.render_prompt(&conversation).unwrap();
        let tokens = self::tokens(renderer.tokenizer(), "Hm\n<channel|>Yes<turn|>");
        let (message, regions) = renderer.parse_response_with_regions(&prompt, &tokens).unwrap();
        assert_eq!(message, Message::text(Role::Assistant, "Yes").with_reasoning("Hm"));
        assert_eq!(
            regions.entries(),
            &[(0..4, Region::Reasoning { message: 0 }), (4..7, Region::Content { message: 0, part: 0 })],
        );
    }

    #[test]
    fn test_gemma_4_renderer_maximum_sequence_length() {
        assert_eq!(renderer(Gemma4Template::E4B).maximum_sequence_length(), 131_072);
        assert_eq!(renderer(Gemma4Template::Dense31B).maximum_sequence_length(), 262_144);
    }

    #[test]
    fn test_gemma_4_renderer_render() {
        let renderer = renderer(Gemma4Template::Unified12B);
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

        // Each part of system content with several parts is followed by a space.
        let system = Message::text(Role::System, " Be ").with_content_part(ContentPart::Text("brief. ".to_string()));
        assert_eq!(
            renderer.render(&Conversation::new(vec![system])),
            rendered(renderer.tokenizer(), &[("<bos><|turn>system\nBe brief. <turn|>\n", false)], Vec::new()),
        );
    }

    #[allow(clippy::single_range_in_vec_init)]
    #[test]
    fn test_gemma_4_renderer_render_consecutive_assistant_messages() {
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
        let renderer = Gemma4Renderer::new(tokenizer, Gemma4Template::Unified12B).unwrap();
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
        let processed = renderer.render_with_alignment(&conversation).unwrap();
        let (conversation, alignment) = processed.into_parts();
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
                ("Hi", Region::Content { message: 0, part: 0 }),
                ("AB", Region::Content { message: 1, part: 0 }),
                ("AB", Region::Content { message: 2, part: 0 }),
            ],
        );

        // The model samples the shared token and the delimiter of the turn but not its header.
        let turn = conversation.turns().spans_at(19).unwrap().next().unwrap();
        assert_eq!(turn, &(11..20, Turn::new(1, vec![1, 2])));
        let supervision = &conversation.rendered().supervision()[turn.0.clone()];
        assert_eq!(supervision, &[false, false, false, false, false, false, false, true, true]);
    }

    #[test]
    fn test_gemma_4_renderer_render_tools() {
        let renderer = renderer(Gemma4Template::Moe26BA4B);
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
            Message::text(Role::Tool, "Sunny!").with_name(""),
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
    fn test_gemma_4_renderer_render_tool_schemas() {
        // The release preserves the trailing space of a one-part list and filters schema keys only in the flattened
        // object. The explicit property maps use all five names that would otherwise be filtered.
        let renderer = renderer(Gemma4Template::Dense31B);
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
    fn test_gemma_4_renderer_render_parallel_tools() {
        let renderer = renderer(Gemma4Template::E4B);
        let first = ToolCall::new("weather", JsonValue::Object(Vec::new())).unwrap();
        let second = ToolCall::new("time", JsonValue::Object(Vec::new())).unwrap();
        let calls = Message::new(Role::Assistant)
            .with_tool_call(first.clone().with_id("a"))
            .with_tool_call(second.clone().with_id("b"));
        let conversation = Conversation::new(vec![
            calls,
            Message::text(Role::Tool, "Noon").with_tool_call_id("b"),
            Message::text(Role::Tool, "Sunny").with_tool_call_id("a"),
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
            Message::text(Role::Tool, "Sunny").with_name("weather"),
        ]);
        assert!(matches!(
            renderer.render(&ambiguous),
            Err(RendererError::InvalidConversation { message })
                if message == "the `tool` message at index 1 does not identify a unique call",
        ));
    }

    #[test]
    fn test_gemma_4_renderer_render_thought_history() {
        let renderer = renderer(Gemma4Template::E2B);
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
            Message::text(Role::Assistant, "A").with_reasoning("R"),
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
            Message::text(Role::Assistant, "A<|channel>thought\nR\n<channel|>B").with_reasoning("R"),
            Message::text(Role::User, "C"),
        ]);
        let processed = renderer.render_with_alignment(&conversation).unwrap();
        assert_origins(
            renderer.tokenizer(),
            &processed,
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
            processed.output().rendered(),
            processed.output().regions(),
            &[("AB", Region::Content { message: 0, part: 0 }), ("C", Region::Content { message: 1, part: 0 })],
        );
    }

    #[test]
    fn test_gemma_4_renderer_render_sampled_tokens() {
        let renderer = renderer(Gemma4Template::Dense31B);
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
            .with_message(Message::text(Role::Tool, "Sunny!"));
        let next_prompt = renderer.render_prompt(&conversation).unwrap();
        let answer_text = "Done.\n<channel|>It is sunny.<turn|>";
        let answer = tokens(tokenizer, answer_text);
        let answer_message = Message::text(Role::Assistant, "It is sunny.").with_reasoning("Done.");
        assert_eq!(renderer.parse_response(&next_prompt, &answer), Ok(answer_message.clone()));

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
    fn test_gemma_4_renderer_render_sampled_tokens_turn_boundaries() {
        let renderer = renderer(Gemma4Template::Dense31B);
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
    fn test_gemma_4_renderer_render_sampled_tokens_tool_results() {
        let renderer = renderer(Gemma4Template::E2B);
        let tokenizer = renderer.tokenizer();
        let user = "<bos><|turn>user\nHi<turn|>\n<|turn>model\n";
        let calls_text = "<|tool_call>call:a{}<tool_call|><|tool_call>call:b{}<tool_call|><|tool_response>";
        let calls = tokens(tokenizer, calls_text);

        // Each call of a sampled response has one result, so the results without names are in the order of the calls.
        // The sampled response marker starts the first result, and the turn stays open for the continuation.
        let conversation = Conversation::new(vec![
            Message::text(Role::User, "Hi"),
            renderer.parse(&calls).unwrap().with_sampled_tokens(calls.clone()),
            Message::text(Role::Tool, "1"),
            Message::text(Role::Tool, "2"),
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
            Message::text(Role::Tool, "2").with_tool_call_id("y"),
            Message::text(Role::Tool, "1").with_name("a"),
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
    fn test_gemma_4_renderer_render_sampled_tokens_tool_continuations() {
        let renderer = renderer(Gemma4Template::E2B);
        let tokenizer = renderer.tokenizer();
        let user = "<bos><|turn>user\nHi<turn|>\n<|turn>model\n";

        // A sampled response continues the turn that the results of a tool call of an earlier message leave open.
        let conversation = Conversation::new(vec![
            Message::text(Role::User, "Hi"),
            Message::new(Role::Assistant).with_tool_call(ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap()),
            Message::text(Role::Tool, "A"),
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
            Message::text(Role::Tool, "1"),
            Message::text(Role::Tool, "2"),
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
    fn test_gemma_4_renderer_render_sampled_tokens_malformed_call() {
        let renderer = renderer(Gemma4Template::E2B);
        let tokenizer = renderer.tokenizer();
        let user = "<bos><|turn>user\nHi<turn|>\n<|turn>model\n";

        // Sampled tokens that do not parse are rendered as they are, and a named tool result can follow them.
        let malformed = tokens(tokenizer, "<|tool_call>call:f{<|tool_response>");
        assert!(matches!(
            renderer.parse(&malformed),
            Err(RendererError::MalformedResponse { message }) if message == "unterminated tool call",
        ));
        let conversation = Conversation::new(vec![
            Message::text(Role::User, "Hi"),
            Message::new(Role::Assistant).with_sampled_tokens(malformed),
            Message::text(Role::Tool, "A").with_name("f"),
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
    fn test_gemma_4_renderer_render_sampled_tokens_unfinished() {
        let renderer = renderer(Gemma4Template::E2B);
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

        // Outside the thought channel, the end of the turn is enough.
        let conversation = Conversation::new(vec![
            Message::text(Role::User, "Hi"),
            Message::new(Role::Assistant)
                .with_sampled_tokens(tokens(tokenizer, "<|channel>thought\nHm\n<channel|>Hel")),
            Message::text(Role::User, "Go on"),
        ]);
        let rendered_conversation = renderer.render(&conversation).unwrap();
        let expected = rendered(
            tokenizer,
            &[
                (user, false),
                ("<|channel>thought\nHm\n<channel|>Hel", true),
                ("<turn|>\n<|turn>user\nGo on<turn|>\n", false),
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
            Message::text(Role::Tool, "A"),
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
    fn test_gemma_4_renderer_render_sampled_tokens_errors() {
        let renderer = renderer(Gemma4Template::E2B);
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
                if message == "the sampled tokens of the `assistant` message at index 3 follow sampled tokens that do \
                    not end with a stop token",
        ));

        // Tool results follow only sampled tokens that end with the response marker.
        let finished = Message::new(Role::Assistant).with_sampled_tokens(tokens(tokenizer, "Done<turn|>"));
        let conversation = Conversation::new(vec![user, finished, Message::text(Role::Tool, "A")]);
        assert!(matches!(
            renderer.render(&conversation),
            Err(RendererError::InvalidConversation { message }) if message == "unexpected `tool` turn at index 2",
        ));
    }

    #[test]
    fn test_gemma_4_renderer_render_sampled_tokens_ambiguous_results() {
        let renderer = renderer(Gemma4Template::E2B);
        let tokenizer = renderer.tokenizer();

        // A positional result needs one result per call.
        let calls =
            tokens(tokenizer, "<|tool_call>call:a{}<tool_call|><|tool_call>call:b{}<tool_call|><|tool_response>");
        let assistant = renderer.parse(&calls).unwrap().with_sampled_tokens(calls.clone());
        let conversation = Conversation::new(vec![assistant, Message::text(Role::Tool, "1")]);
        assert!(matches!(
            renderer.render(&conversation),
            Err(RendererError::InvalidConversation { message })
                if message == "the `tool` message at index 1 does not identify a unique call",
        ));

        // Mixing positions with identifiers would assign both results to `b`.
        let assistant = Message::new(Role::Assistant)
            .with_tool_call(ToolCall::new("a", JsonValue::Object(Vec::new())).unwrap().with_id("x"))
            .with_tool_call(ToolCall::new("b", JsonValue::Object(Vec::new())).unwrap().with_id("y"))
            .with_sampled_tokens(calls);
        let conversation = Conversation::new(vec![assistant, Message::text(Role::Tool, "2").with_tool_call_id("y")]);
        assert!(matches!(
            renderer.render(&conversation.clone().with_message(Message::text(Role::Tool, "1"))),
            Err(RendererError::InvalidConversation { message })
                if message == "the `tool` message at index 2 does not identify a unique call",
        ));

        // A call identifier can account for at most one result.
        assert!(matches!(
            renderer.render(&conversation.with_message(Message::text(Role::Tool, "1").with_tool_call_id("y"))),
            Err(RendererError::InvalidConversation { message })
                if message == "the `tool` message at index 2 does not identify a unique call",
        ));
    }

    #[test]
    fn test_gemma_4_renderer_render_media() {
        let renderer = renderer(Gemma4Template::E4B);
        let message = Message::new(Role::User)
            .with_content_part(ContentPart::Image { token_count: 2 })
            .with_content_part(ContentPart::Video { token_count: 1, timestamps: vec![1, 65] })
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
    fn test_gemma_4_renderer_render_errors() {
        let renderer = renderer(Gemma4Template::Dense31B);
        let call = ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap();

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
        let conversation = Conversation::new(vec![Message::text(Role::User, "A"), Message::text(Role::Tool, "B")]);
        assert!(matches!(
            renderer.render(&conversation),
            Err(RendererError::InvalidConversation { message }) if message == "unexpected `tool` turn at index 1",
        ));

        // Validate the role before attempting to serialize an invalid function name.
        let invalid = ToolCall::new("f:", JsonValue::Object(Vec::new())).unwrap();
        let conversation = Conversation::new(vec![Message::text(Role::User, "A").with_tool_call(invalid)]);
        assert!(matches!(
            renderer.render(&conversation),
            Err(RendererError::InvalidConversation { message }) if message == "`user` messages cannot have tool calls",
        ));

        // Tool results carry text and cannot themselves request another tool.
        let conversation = Conversation::new(vec![
            Message::new(Role::Assistant).with_tool_call(call.clone()),
            Message::text(Role::Tool, "A").with_tool_call(call.clone()),
        ]);
        assert!(matches!(
            renderer.render(&conversation),
            Err(RendererError::InvalidConversation { message }) if message == "`tool` messages cannot have tool calls",
        ));
        let conversation = Conversation::new(vec![
            Message::new(Role::Assistant).with_tool_call(call),
            Message::new(Role::Tool).with_content_part(ContentPart::Image { token_count: 1 }),
        ]);
        assert!(matches!(
            renderer.render(&conversation),
            Err(RendererError::InvalidConversation { message }) if message == "tool results require text",
        ));
    }

    #[test]
    fn test_gemma_4_renderer_render_media_errors() {
        let renderer = renderer(Gemma4Template::Dense31B);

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

        // Each video needs at least one frame, in presentation order.
        let message =
            Message::new(Role::User).with_content_part(ContentPart::Video { token_count: 1, timestamps: Vec::new() });
        assert!(matches!(
            renderer.render(&Conversation::new(vec![message])),
            Err(RendererError::InvalidConversation { message })
                if message == "video timestamps must be non-empty and in presentation order",
        ));
        let message =
            Message::new(Role::User).with_content_part(ContentPart::Video { token_count: 1, timestamps: vec![2, 1] });
        assert!(matches!(
            renderer.render(&Conversation::new(vec![message])),
            Err(RendererError::InvalidConversation { message })
                if message == "video timestamps must be non-empty and in presentation order",
        ));
    }

    #[test]
    fn test_gemma_4_renderer_render_tool_errors() {
        let renderer = renderer(Gemma4Template::Dense31B);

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
            Message::text(Role::Tool, "<|").with_content_part(ContentPart::Text("\"|>".to_string())),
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
    fn test_gemma_4_renderer_render_release_parity() {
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
    }

    #[test]
    fn test_gemma_4_renderer_render_with_alignment() {
        let renderer = renderer(Gemma4Template::E4B);
        let arguments = JsonValue::parse(r#"{"a":"b"}"#).unwrap();
        let conversation = Conversation::new(vec![
            Message::new(Role::System).with_content_part(ContentPart::Text(" Hi ".to_string())),
            Message::text(Role::User, "See ")
                .with_content_part(ContentPart::Text(" ".to_string()))
                .with_content_part(ContentPart::Image { token_count: 2 })
                .with_content_part(ContentPart::Video { token_count: 1, timestamps: vec![1, 65] }),
            Message::text(Role::Assistant, "Done")
                .with_reasoning("Hm")
                .with_tool_call(ToolCall::new("f", arguments).unwrap().with_id("call")),
            Message::text(Role::Tool, "x")
                .with_content_part(ContentPart::Text("y".to_string()))
                .with_tool_call_id("call"),
            Message::text(Role::Assistant, "Bye"),
        ])
        .with_tool(Tool::new("f"))
        .with_reasoning_effort(ReasoningEffort::Named("enabled".to_string()));
        let processed = renderer.render_with_alignment(&conversation).unwrap();
        assert_eq!(processed.output().rendered(), &renderer.render(&conversation).unwrap());

        // The tool result repeats the name of the call, so the name comes from the message with the call.
        assert_origins(
            renderer.tokenizer(),
            &processed,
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
            processed.output().rendered(),
            processed.output().turns(),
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
            processed.output().rendered(),
            processed.output().regions(),
            &[
                ("<|think|>", Region::Setting),
                ("Hi", Region::Content { message: 0, part: 0 }),
                ("<|tool>declaration:f{description:<|\"|><|\"|>}<tool|>", Region::ToolDeclaration { tool: 0 }),
                ("See", Region::Content { message: 1, part: 0 }),
                ("<|image><|image|><|image|><image|>", Region::Content { message: 1, part: 2 }),
                (
                    "00:01 <|image><|video|><image|> 01:05 <|image><|video|><image|>",
                    Region::Content { message: 1, part: 3 },
                ),
                ("<|channel>thought\nHm\n<channel|>", Region::Reasoning { message: 2 }),
                ("<|tool_call>call:f{a:<|\"|>b<|\"|>}<tool_call|>", Region::ToolCall { message: 2, call: 0 }),
                ("<|tool_response>response:f{value:<|\"|>xy<|\"|>}<tool_response|>", Region::ToolResult { message: 3 }),
                ("x", Region::Content { message: 3, part: 0 }),
                ("y", Region::Content { message: 3, part: 1 }),
                ("Done", Region::Content { message: 2, part: 0 }),
                ("Bye", Region::Content { message: 4, part: 0 }),
            ],
        );
    }

    #[test]
    fn test_gemma_4_renderer_render_prompt() {
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        let prefix = "<bos><|turn>user\nHi<turn|>\n<|turn>model\n";
        for template in [Gemma4Template::E2B, Gemma4Template::E4B] {
            let renderer = renderer(template);
            assert_eq!(
                renderer.render_prompt(&conversation),
                rendered(renderer.tokenizer(), &[(prefix, false)], Vec::new()),
            );
        }

        let renderer = renderer(Gemma4Template::Dense31B);
        assert_eq!(
            renderer.render_prompt(&conversation),
            rendered(renderer.tokenizer(), &[(prefix, false), ("<|channel>thought\n<channel|>", false)], Vec::new()),
        );

        // Whitespace leaves the model turn open, so thinking starts immediately after the tool results.
        let call = ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap();
        let conversation = Conversation::new(vec![
            Message::text(Role::User, "Hi"),
            Message::text(Role::Assistant, " ").with_tool_call(call),
            Message::text(Role::Tool, "A"),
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
    fn test_gemma_4_renderer_render_prompt_after_tool_content() {
        // The template still selects the prefix for tool results when assistant text closed the turn.
        let renderer = renderer(Gemma4Template::Dense31B);
        let tokenizer = renderer.tokenizer();
        let call = ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap();
        let conversation = Conversation::new(vec![
            Message::text(Role::Assistant, "answer").with_tool_call(call),
            Message::text(Role::Tool, "A"),
        ]);
        let prompt = renderer.render_prompt(&conversation).unwrap();
        assert!(prompt.tokens().ends_with(&tokens(tokenizer, "answer<turn|>\n")));

        let conversation = conversation.with_reasoning_effort(ReasoningEffort::Named("enabled".into()));
        let prompt = renderer.render_prompt(&conversation).unwrap();
        assert!(prompt.tokens().ends_with(&tokens(tokenizer, "answer<turn|>\n<|channel>thought\n")));
    }

    #[test]
    #[ignore = "requires a Gemma 4 31B-IT tokenizer in `RYFT_GEMMA_4_RELEASE_DIRECTORY`"]
    fn test_gemma_4_renderer_render_prompt_release_parity() {
        // The release template at `68abe48010cb` supplies the empty thought channel before sampling.
        let renderer = release_renderer();
        let tokenizer = renderer.tokenizer();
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
    fn test_gemma_4_renderer_render_prompt_with_alignment() {
        // The text after the result ends the turn, but the response to it has no header and continues the turn.
        let renderer = renderer(Gemma4Template::Dense31B);
        let call = ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap();
        let conversation = Conversation::new(vec![
            Message::text(Role::Assistant, "answer").with_tool_call(call),
            Message::text(Role::Tool, "A"),
        ])
        .with_reasoning_effort(ReasoningEffort::Named("enabled".to_string()));
        let processed = renderer.render_prompt_with_alignment(&conversation).unwrap();
        assert_eq!(processed.output().rendered(), &renderer.render_prompt(&conversation).unwrap());

        let answer = "<|turn>model\n<|tool_call>call:f{}<tool_call|><|tool_response>response:f{value:<|\"|>A<|\"|>}\
            <tool_response|>answer<turn|>";
        assert_labels(
            renderer.tokenizer(),
            processed.output().rendered(),
            processed.output().turns(),
            &[
                ("<|turn>system\n<|think|>\n<turn|>", Turn::new(0, vec![])),
                (answer, Turn::new(1, vec![0, 1])),
                ("<|channel>thought\n", Turn::new(1, vec![0, 1])),
            ],
        );
        let (range, region) = processed.output().regions().entries().last().unwrap();
        assert_eq!(*region, Region::GenerationPrefix);
        assert_eq!(processed.output().turns().entries().last().unwrap().0, *range);

        // The prefix belongs to the turn of a sampled response but does not come from its message.
        let sampled = tokens(renderer.tokenizer(), "Hm\n<channel|>B<turn|>");
        let conversation = conversation.with_message(Message::new(Role::Assistant).with_sampled_tokens(sampled));
        let processed = renderer.render_with_alignment(&conversation).unwrap();
        let conversation = processed.output();
        assert_eq!(
            processed.alignment().targets(from_ref(&(2..3)), Projection::Contained).as_deref(),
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
    fn test_gemma_4_renderer_stop_tokens() {
        assert_eq!(renderer(Gemma4Template::E2B).stop_tokens(), &[257, 258, 259]);
    }

    #[test]
    fn test_gemma_4_renderer_parse() {
        let renderer = renderer(Gemma4Template::E2B);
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
            Ok(Message::text(Role::Assistant, "Visible.").with_reasoning("Think.")),
        );
        assert_eq!(
            renderer.parse(&tokens(renderer.tokenizer(), "<channel|>Visible.")),
            Ok(Message::text(Role::Assistant, "Visible.")),
        );
    }

    #[test]
    fn test_gemma_4_renderer_parse_errors() {
        let renderer = renderer(Gemma4Template::E2B);

        // The first stop ends the response even when a later token is also a stop.
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "Hi<turn|><eos>")),
            Err(RendererError::MalformedResponse { message })
                if message == "unexpected token `<eos>` at position 3 after the stop token",
        ));

        // Only a complete thought channel can precede visible output.
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "<|channel>thought\nHmm")),
            Err(RendererError::MalformedResponse { message }) if message == "unterminated thought channel",
        ));
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "<|channel>idea\n<channel|>")),
            Err(RendererError::MalformedResponse { message }) if message == "expected a `thought` channel",
        ));

        // Tool calls require balanced markers and ordinary payload text between delimiters.
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "<|tool_call>")),
            Err(RendererError::MalformedResponse { message }) if message == "unterminated tool call",
        ));
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "<|tool_call>call:f{x:<|turn>}<tool_call|>")),
            Err(RendererError::MalformedResponse { message })
                if message == "unexpected control token in assistant text",
        ));

        // The function and argument names must fit the unquoted grammar.
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "<|tool_call>f{}<tool_call|>")),
            Err(RendererError::MalformedResponse { message }) if message == "expected a `call:name{...}` block",
        ));
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "<|tool_call>call:f:g{}<tool_call|>")),
            Err(RendererError::MalformedResponse { message }) if message == "invalid function name `f:g`",
        ));
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "<|tool_call>call:f{a\\b:1}<tool_call|>")),
            Err(RendererError::MalformedResponse { message }) if message == "invalid argument name `a\\b`",
        ));

        // String values require Gemma delimiters.
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "<|tool_call>call:f{a:\"x\"}<tool_call|>")),
            Err(RendererError::MalformedResponse { message }) if message == "expected a Gemma 4 string delimiter",
        ));
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "<|tool_call>call:f{a:<|\"|>x}<tool_call|>")),
            Err(RendererError::MalformedResponse { message }) if message == "unterminated tool string",
        ));

        // The converted argument object must be valid JSON.
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "<|tool_call>call:f{a:1<tool_call|>")),
            Err(RendererError::MalformedResponse { message })
                if message == "invalid tool arguments for `f`: invalid JSON: unexpected end of input at byte 6",
        ));
        assert!(matches!(
            renderer.parse(&tokens(renderer.tokenizer(), "<|tool_call>call:f{a:None}<tool_call|>")),
            Err(RendererError::MalformedResponse { message })
                if message == "invalid tool arguments for `f`: invalid JSON: unexpected character `N` at byte 5",
        ));
    }

    #[test]
    fn test_gemma_4_renderer_parse_with_regions() {
        let renderer = renderer(Gemma4Template::E2B);
        let call = ToolCall::new("f", JsonValue::parse(r#"{"x":"a"}"#).unwrap()).unwrap();
        let message = Message::new(Role::Assistant)
            .with_reasoning("Hm.")
            .with_tool_call(call.clone())
            .with_tool_call(call);
        assert_parsed_regions(&renderer, &message);
        assert_parsed_regions(&renderer, &Message::text(Role::Assistant, "Hi").with_reasoning("Hm."));

        // The prompt can already contain the start of the thought channel. An empty channel has no region.
        assert_response_regions(
            &renderer,
            renderer.tokenizer(),
            "Hm.\n<channel|>Hi<turn|>",
            &[("Hm.\n<channel|>", Region::Reasoning { message: 0 }), ("Hi", Region::Content { message: 0, part: 0 })],
        );
        assert_response_regions(
            &renderer,
            renderer.tokenizer(),
            "<|channel>thought\n<channel|>Hi",
            &[("Hi", Region::Content { message: 0, part: 0 })],
        );
    }
}
