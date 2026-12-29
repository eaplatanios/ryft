use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::mem::take;
use std::ops::Range;

use crate::renderers::conversations::{
    ContentPart, Conversation, MediaKind, Message, MessagePart, ReasoningEffort, Region, RenderedConversation,
    RenderedConversationBuilder, Role, Tool, ToolCall, ToolDeclaration, ToolResult,
};
use crate::renderers::json::{JsonError, JsonFormat, JsonValue, write_string};
use crate::renderers::responses::{
    ArgumentSyntax, ResponseEnd, ResponseFormat, ResponseParser, ResponsePartKind, ResponsePiece, ResponseWriter,
    ToolCallDelta, ValueDelta,
};
use crate::renderers::{Renderer, RendererError, impl_render_methods, require_special_token};
use crate::{Annotations, SpecialTokenDecoding, SpecialTokenEncoding, TokenId, Tokenizer, Tokens};

/// Chat template of a GLM checkpoint. The variants share the response syntax and the same
/// [maximum context length](Self::maximum_sequence_length).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum GlmTemplate {
    /// [GLM 5.2](https://huggingface.co/zai-org/GLM-5.2/blob/main/chat_template.jinja) allows disabling thinking
    /// and drops reasoning before the last user turn by default.
    V5_2,

    /// [GLM 5.3](https://huggingface.co/zai-org/GLM-5.3/blob/main/chat_template.jinja) adds low reasoning effort,
    /// preserves earlier reasoning by default and orders identified results by their calls.
    V5_3,

    /// [GLM 5.4](https://huggingface.co/zai-org/GLM-5.4/blob/main/chat_template.jinja) also accepts images and videos.
    V5_4,
}

impl GlmTemplate {
    /// Returns the maximum context length of the template in tokens, given by `max_position_embeddings` in the
    /// text configuration of the release.
    #[inline]
    pub fn maximum_sequence_length(self) -> usize {
        match self {
            Self::V5_2 | Self::V5_3 | Self::V5_4 => 1_048_576,
        }
    }

    /// Returns the markers that the release tokenizer does not flag as special. Pass them to
    /// [`HuggingFaceTokenizer::with_special_tokens`](crate::HuggingFaceTokenizer::with_special_tokens).
    pub fn special_tokens(self) -> &'static [&'static str] {
        const MARKERS: &[&str] = &[
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
            "<arg_key>",
            "</arg_key>",
            "<arg_value>",
            "</arg_value>",
            "<tool_response>",
            "</tool_response>",
            "<|image|>",
            "<|video|>",
        ];

        // Only the vision template reserves the two media placeholders in ordinary text.
        match self {
            Self::V5_2 | Self::V5_3 => &MARKERS[..MARKERS.len() - 2],
            Self::V5_4 => MARKERS,
        }
    }

    /// Returns the model name for diagnostics.
    fn name(self) -> &'static str {
        match self {
            Self::V5_2 => "GLM 5.2",
            Self::V5_3 => "GLM 5.3",
            Self::V5_4 => "GLM 5.4",
        }
    }
}

/// Text of the tool declarations before the first tool.
const TOOLS_START: &str = concat!(
    "\n# Tools\n\n",
    "You may call one or more functions to assist with the user query.\n\n",
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
);

/// Text of the tool declarations after the line of the last tool.
const TOOLS_END: &str = concat!(
    "</tools>\n\n",
    "For each function call, output the function name and arguments within the following XML format:\n",
);

/// Example of a tool call at the end of the tool declarations, which contains the markers themselves.
const TOOL_CALL_EXAMPLE: &str = concat!(
    "<tool_call>{function-name}",
    "<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value>",
    "<arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call>",
);

/// [`Renderer`] for GLM 5.2, 5.3, and 5.4. Select the checkpoint with [`GlmTemplate`].
///
/// # Format
///
/// A conversation starts with `[gMASK]<sop>` and consists of turns. A turn starts with the token of its role and has no
/// end token, so it ends where the next one starts:
///
/// ```text
/// Conversation                      Tokens
/// ────────────────────────────      ──────────────────────────────────────────────────────────────────
///                                   [gMASK]<sop>
/// Reasoning Effort                  <|system|>Reasoning Effort: Max
/// Tools                             <|system|>\n# Tools\n\n…
/// User       Text("Paris?")         <|user|>Paris?
/// Assistant  Reasoning("Hm")        <|assistant|><think>Hm</think>
///            Text("Let me look.")   Let me look.
///            ToolCall(f({"x": 1}))  <tool_call>f<arg_key>x</arg_key><arg_value>1</arg_value></tool_call>
/// Tool       ToolResult("A")        <|observation|><tool_response>A</tool_response>
///            ToolResult("B")        <tool_response>B</tool_response>
/// ```
///
///   - The reasoning effort defaults to `max`. All versions accept `high`. GLM 5.2 also accepts `none` to disable
///     thinking and omit the effort turn. GLM 5.3 and 5.4 always open a thought and also accept `low`. The renderer
///     rejects unsupported efforts that the template would silently interpret as `max`.
///   - The tool declarations have one JSON object per line with the keys `name`, `description`, `parameters` and,
///     for a [return schema](Tool::with_return_schema), `response`, spelled with [`JsonFormat::Spaced`]. The template
///     omits the type of a tool and skips deferred functions, retaining the tools block even if every function is
///     deferred. The renderer rejects namespaces.
///   - System and user messages consist of their text. The renderer rejects developer messages, which the template
///     would silently omit.
///   - An assistant message has its reasoning between `<think>` and `</think>`, which are also there if it has none.
///     The template trims the text at both ends but not the reasoning. An argument of a tool call that is a string is
///     written as it is, and every other value is written as JSON with [`JsonFormat::Spaced`].
///   - Consecutive tool messages share one turn. GLM 5.3 and 5.4 render results in the order of the preceding
///     assistant's calls if the identifiers on each side are non-empty and unique and each result matches a call.
///     Otherwise, they keep the supplied order, as GLM 5.2 always does. The output omits names and identifiers.
///
/// Use [`Self::with_preserve_reasoning`] to control whether authored reasoning before the last user message appears.
/// GLM 5.2 drops it by default. GLM 5.3 and 5.4 keep it.
///
/// # Media
///
/// GLM 5.4 accepts images and video in messages and tool results. Supply feature counts after spatial merging and one
/// [`VideoFrame`](crate::VideoFrame) per temporal group, with the timestamp of its first frame. The renderer follows
/// the [release processor] and writes each frame as an image followed by its timestamp rounded to the nearest tenth
/// of a second. The vision encoder supplies the features separately. The model has no audio encoder. Earlier releases
/// accept only text.
///
/// For parity with the processor, divide the original frame index by the frame rate and pass the result directly
/// to [`VideoTimestamp::from_secs_f64`](crate::VideoTimestamp::from_secs_f64). Rounding to nanoseconds first can
/// change the last digit of the rendered timestamp.
///
/// # Tokenizer
///
/// The renderer requires that all markers of the format are special tokens, so that no text of a message or a tool can
/// inject a marker. The template has no such protection. The `tokenizer.json` file of the release does not flag the
/// [markers](GlmTemplate::special_tokens) such as `<think>` and `<tool_call>`, so flag them after loading it.
///
/// ```rust,no_run
/// # use ryft_sequences::{GlmRenderer, GlmTemplate, HuggingFaceTokenizer};
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let template = GlmTemplate::V5_4;
/// let tokenizer = HuggingFaceTokenizer::from_file("tokenizer.json")?.with_special_tokens(template.special_tokens())?;
/// let renderer = GlmRenderer::new(tokenizer, template)?;
/// # Ok(())
/// # }
/// ```
///
/// The file also lists other tokens that are not special, such as `/nothink`. The tokenizer recognizes them in text,
/// but they have no role in the structure of a conversation.
///
/// The template interprets the text before `</think>` in the content of an assistant message as its reasoning, while
/// the renderer keeps it as text. Use [`Message::with_reasoning`] instead.
///
/// # Supervision
///
/// The supervision mask marks what the model samples after the generation prefix. The prefix is `<|assistant|><think>`,
/// or `<|assistant|><think></think>` if thinking is disabled. The mask also excludes the `</think>` of a message whose
/// reasoning the template removes, because the model did not answer without reasoning there.
///
/// The model ends a response with the role token of the next turn, so the mask includes a `<|user|>` or
/// `<|observation|>` after an assistant message. If a complete assistant message ends the conversation,
/// [`Renderer::render`] appends this stop token, which is `<|observation|>` after tool calls and `<|user|>` otherwise.
/// The template ends without it, but the model could then not learn from the conversation where to stop.
///
/// # Message Parts
///
/// The parts of an assistant message must have the order of the template, which is reasoning, text and tool calls. The
/// renderer rejects any other order. Empty reasoning and blank text after these parts render nothing, so the renderer
/// accepts them. The format has no commentary, so the renderer rejects it.
///
/// The renderer rejects JSON results and failed results because the template cannot mark them.
///
/// The last part of an [incomplete message](Message::with_is_complete) stays open if it is reasoning or text. The
/// renderer trims its text as in a complete message. Reasoning in such a message requires that thinking is enabled,
/// because the generation prefix otherwise ends the thought.
///
/// # Sampled Tokens
///
/// The [sampled tokens](Message::with_sampled_tokens) of an assistant message follow the generation prefix. The stop
/// token at their end decides what comes next.
///
///   - After `<|user|>` or `<|observation|>`, a turn with that role continues right after the sampled token. Every
///     other turn starts with its own role token.
///   - After `<|endoftext|>`, no message can follow and no prompt can be rendered.
///   - If sampling ended before a stop token, neither a prompt nor another response can follow directly. Before any
///     other message, the renderer appends `</think>` as context if the thought is still open. To continue sampling
///     instead, mark the message as [incomplete](Message::with_is_complete).
///
/// Sampled tokens keep their reasoning in the context of later turns.
///
/// # Parsing
///
/// Use [`Renderer::response_parser`] with the prompt to parse a response. When thinking is enabled, the response
/// starts inside a thought. In GLM 5.4 the [response template] also allows a tool call to end the thought without
/// `</think>`. Without a prompt, [`Renderer::parse`] uses `</think>` to recognize reasoning and otherwise treats the
/// preceding text as content. An empty thought is not a part. Text and tool calls can follow in any order.
///
/// The renderer rejects text after a tool call, so keep the sampled tokens of such a response.
///
/// The format does not distinguish the string `"3"` from the number `3` in the arguments of a tool call. An argument is
/// a string if it is not valid JSON or if its schema accepts a string but not the type of the JSON value. For example,
/// `3` is a string and `null` is not if the schema accepts strings and `null`. Every other argument becomes the
/// corresponding JSON value. [`Renderer::response_parser`] reads the schemas from the tool declarations in the prompt,
/// while [`Renderer::parse`] has none. See [`GlmResponseFormat::with_tools`] for the schemas that accept a string.
///
/// [release processor]: https://huggingface.co/zai-org/GLM-5.4/blob/main/processor_config.json
/// [response template]: https://huggingface.co/zai-org/GLM-5.4/blob/main/tokenizer_config.json
#[derive(Clone, Debug)]
pub struct GlmRenderer<T: Tokenizer> {
    /// Tokenizer of the model.
    tokenizer: T,

    /// Chat template of the checkpoint.
    template: GlmTemplate,

    /// Whether the reasoning before the last user message is rendered.
    preserve_reasoning: bool,

    /// Identifiers of the special tokens of the format.
    special_tokens: GlmSpecialTokens,

    /// End of text and the roles that can follow a response, in the order of `eos_token_id` in the configuration of the
    /// release.
    stop_tokens: [TokenId; 3],
}

impl<T: Tokenizer> GlmRenderer<T> {
    /// Creates a [`GlmRenderer`] for `template` with its default reasoning policy and the given `tokenizer`.
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::MissingSpecialToken`] if a token of the format is missing or is an ordinary token of
    /// `tokenizer`. See [Tokenizer](Self#tokenizer) for how to flag the markers of the release as special.
    pub fn new(tokenizer: T, template: GlmTemplate) -> Result<Self, RendererError> {
        let special_tokens = GlmSpecialTokens {
            mask: require_special_token(&tokenizer, "[gMASK]")?,
            sequence_start: require_special_token(&tokenizer, "<sop>")?,
            end_of_text: require_special_token(&tokenizer, "<|endoftext|>")?,
            system: require_special_token(&tokenizer, "<|system|>")?,
            user: require_special_token(&tokenizer, "<|user|>")?,
            assistant: require_special_token(&tokenizer, "<|assistant|>")?,
            observation: require_special_token(&tokenizer, "<|observation|>")?,
            think_start: require_special_token(&tokenizer, "<think>")?,
            think_end: require_special_token(&tokenizer, "</think>")?,
            tool_call_start: require_special_token(&tokenizer, "<tool_call>")?,
            tool_call_end: require_special_token(&tokenizer, "</tool_call>")?,
            argument_key_start: require_special_token(&tokenizer, "<arg_key>")?,
            argument_key_end: require_special_token(&tokenizer, "</arg_key>")?,
            argument_value_start: require_special_token(&tokenizer, "<arg_value>")?,
            argument_value_end: require_special_token(&tokenizer, "</arg_value>")?,
            tool_response_start: require_special_token(&tokenizer, "<tool_response>")?,
            tool_response_end: require_special_token(&tokenizer, "</tool_response>")?,
            media: match template {
                GlmTemplate::V5_2 | GlmTemplate::V5_3 => None,
                GlmTemplate::V5_4 => {
                    // The processor expands this marker into frames before the model sees the video.
                    require_special_token(&tokenizer, "<|video|>")?;
                    Some(GlmMediaTokens {
                        image_start: require_special_token(&tokenizer, "<|begin_of_image|>")?,
                        image: require_special_token(&tokenizer, "<|image|>")?,
                        image_end: require_special_token(&tokenizer, "<|end_of_image|>")?,
                        video_start: require_special_token(&tokenizer, "<|begin_of_video|>")?,
                        video_end: require_special_token(&tokenizer, "<|end_of_video|>")?,
                    })
                }
            },
        };
        let stop_tokens = [special_tokens.end_of_text, special_tokens.user, special_tokens.observation];
        let preserve_reasoning = template != GlmTemplate::V5_2;
        Ok(Self { tokenizer, template, preserve_reasoning, special_tokens, stop_tokens })
    }

    /// Sets whether to keep reasoning before the last user message. Passing `true` corresponds to setting
    /// `clear_thinking` to `false` in the chat template.
    #[inline]
    pub fn with_preserve_reasoning(mut self, preserve_reasoning: bool) -> Self {
        self.preserve_reasoning = preserve_reasoning;
        self
    }

    /// Returns the tokenizer of this renderer.
    #[inline]
    pub fn tokenizer(&self) -> &T {
        &self.tokenizer
    }

    /// Returns the chat template of this renderer.
    #[inline]
    pub fn template(&self) -> GlmTemplate {
        self.template
    }

    /// Returns whether the renderer keeps the reasoning before the last user message.
    #[inline]
    pub fn preserve_reasoning(&self) -> bool {
        self.preserve_reasoning
    }

    /// Returns the tools that `prompt`, the tokens of a rendered conversation, declares. They have no descriptions.
    fn declared_tools(&self, prompt: &[TokenId]) -> Result<Vec<Tool>, RendererError> {
        // The example after the declarations contains the first tool call of a conversation with tools.
        let special_tokens = &self.special_tokens;
        let Some(end) = prompt.iter().position(|token| *token == special_tokens.tool_call_start) else {
            return Ok(Vec::new());
        };
        let start =
            prompt[..end].iter().rposition(|token| *token == special_tokens.system).map_or(0, |start| start + 1);
        let text = self.tokenizer.decode(&prompt[start..end], SpecialTokenDecoding::Keep)?;
        let declarations = text.strip_prefix(TOOLS_START).unwrap_or_default().lines();
        let parse_tool = |line: &str| {
            let tool = JsonValue::parse_envelope(line).ok()?;
            let JsonValue::String(name) = tool.get("name")? else { return None };
            Some(Tool::new(name).with_parameters(tool.get("parameters")?.clone()))
        };
        Ok(declarations.map_while(parse_tool).collect())
    }

    /// Appends the turns of `conversation` to `rendering`, followed by the generation prefix if `prompt` is `true` and
    /// by the stop token of a complete assistant message otherwise.
    fn render_turns(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        conversation: &Conversation,
        prompt: bool,
    ) -> Result<(), RendererError> {
        let special_tokens = &self.special_tokens;
        let effort = match conversation.reasoning_effort() {
            None => Some("Max"),
            Some(ReasoningEffort::Named(name)) if name == "max" => Some("Max"),
            Some(ReasoningEffort::Named(name)) if name == "high" => Some("High"),
            Some(ReasoningEffort::Named(name)) if name == "none" && self.template == GlmTemplate::V5_2 => None,
            Some(ReasoningEffort::Named(name)) if name == "low" && self.template != GlmTemplate::V5_2 => Some("Low"),
            Some(ReasoningEffort::Named(_) | ReasoningEffort::Value(_)) => {
                return Err(RendererError::InvalidConversation {
                    message: format!(
                        "the {} reasoning effort must be `{}`, `high` or `max`",
                        self.template.name(),
                        if self.template == GlmTemplate::V5_2 { "none" } else { "low" },
                    ),
                });
            }
        };

        let thinking = effort.is_some();

        conversation.validate()?;
        let messages = conversation.messages();

        rendering.push_tokens(&[special_tokens.mask, special_tokens.sequence_start])?;

        if let Some(effort) = effort {
            rendering.begin_turn();
            rendering.begin_region(Region::Setting);
            rendering.push_tokens(&[special_tokens.system])?;
            rendering.push_text("Reasoning Effort: ", None);
            rendering.push_text(effort, None);
            rendering.end_region();
        }

        if !conversation.tools().is_empty() {
            self.render_role(rendering, TurnState::Closed, special_tokens.system)?;
            self.render_tools(rendering, conversation.tools())?;
        }

        let last_user = messages.iter().rposition(|message| message.role() == Role::User);
        let mut state = TurnState::Closed;
        for (index, message) in messages.iter().enumerate() {
            if state == TurnState::Stopped(special_tokens.end_of_text) {
                return Err(RendererError::InvalidConversation {
                    message: format!(
                        "the `{}` message at index {} follows sampled tokens \
                         that end the conversation with `<|endoftext|>`",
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

            let role = match message.role() {
                Role::System => special_tokens.system,
                Role::Developer => {
                    return Err(RendererError::InvalidConversation {
                        message: format!("the {} format has no developer messages", self.template.name()),
                    });
                }
                Role::User => special_tokens.user,
                Role::Assistant => special_tokens.assistant,
                Role::Tool => special_tokens.observation,
            };

            // The first tool message renders the complete observation in the order chosen by the template.
            if message.role() == Role::Tool && index > 0 && messages[index - 1].role() == Role::Tool {
                continue;
            }

            self.render_role(rendering, state, role)?;
            if message.role() != Role::Tool {
                rendering.add_message(index);
            }

            state = match message.role() {
                Role::System | Role::User => {
                    for (part, content) in message.content().enumerate() {
                        rendering.begin_region(Region::Part { message: index, part });
                        self.render_content(rendering, content, index)?;
                        rendering.end_region();
                    }
                    TurnState::Closed
                }
                Role::Developer => unreachable!("developer messages have no role token"),
                Role::Assistant => match message.response_tokens() {
                    Some(response_tokens) => {
                        self.render_think_prefix(rendering, thinking)?;
                        let stop_token = rendering.push_response_tokens(
                            response_tokens,
                            &self.stop_tokens,
                            index,
                            message.is_complete(),
                        )?;

                        // Before a later message, close an unfinished thought with unsupervised context.
                        let tokens = response_tokens.tokens();
                        let in_thought = thinking
                            && !tokens.contains(&special_tokens.think_end)
                            && !(self.template == GlmTemplate::V5_4
                                && tokens.contains(&special_tokens.tool_call_start));
                        if in_thought && stop_token.is_none() && index + 1 < messages.len() {
                            rendering.push_tokens(&[special_tokens.think_end])?;
                        }

                        match stop_token {
                            Some(token) => TurnState::Stopped(token),
                            None if message.is_complete() => TurnState::Unfinished,
                            None => TurnState::Incomplete,
                        }
                    }
                    None => {
                        let keeps_reasoning = self.preserve_reasoning || last_user.is_none_or(|last| index > last);
                        self.render_assistant_message(rendering, message, index, thinking, keeps_reasoning)?;
                        if message.is_complete() { TurnState::Answered } else { TurnState::Incomplete }
                    }
                },
                Role::Tool => {
                    self.render_results(rendering, messages, index)?;
                    TurnState::Closed
                }
            };
        }

        match state {
            TurnState::Stopped(token) if prompt && token == special_tokens.end_of_text => {
                Err(RendererError::InvalidConversation {
                    message: "a prompt cannot follow sampled tokens that end the conversation".to_string(),
                })
            }
            TurnState::Unfinished if prompt => Err(RendererError::InvalidConversation {
                message: "a prompt cannot follow sampled tokens that do not end with a stop token".to_string(),
            }),
            TurnState::Closed | TurnState::Answered | TurnState::Stopped(_) if prompt => {
                rendering.begin_region(Region::GenerationPrefix);
                self.render_role(rendering, TurnState::Closed, special_tokens.assistant)?;
                self.render_think_prefix(rendering, thinking)?;
                rendering.end_region();
                Ok(())
            }
            TurnState::Answered => {
                let has_calls = messages.last().is_some_and(|message| message.tool_calls().next().is_some());
                rendering.set_supervised(true)?;
                rendering.push_tokens(&[if has_calls { special_tokens.observation } else { special_tokens.user }])?;
                rendering.set_supervised(false)
            }
            TurnState::Closed | TurnState::Stopped(_) | TurnState::Unfinished | TurnState::Incomplete => Ok(()),
        }
    }

    /// Starts a turn with `role`, the token of its role. `state` describes the end of the previous turn. The token is
    /// supervised if it ends an assistant message, and it is not repeated if the model already sampled it.
    fn render_role(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        state: TurnState,
        role: TokenId,
    ) -> Result<(), RendererError> {
        rendering.end_fragment()?;
        rendering.begin_turn();
        if state != TurnState::Stopped(role) {
            rendering.set_supervised(state == TurnState::Answered && self.stop_tokens.contains(&role))?;
            rendering.push_tokens(&[role])?;
            rendering.set_supervised(false)?;
        }
        Ok(())
    }

    /// Appends the part of the generation prefix after `<|assistant|>`, which opens a thought and also ends it unless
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

    /// Renders consecutive tool messages as one observation, retaining the source of each result even when the
    /// template reorders results across messages.
    fn render_results(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        messages: &[Message],
        start: usize,
    ) -> Result<(), RendererError> {
        let messages_in_turn =
            messages.iter().enumerate().skip(start).take_while(|(_, message)| message.role() == Role::Tool);

        // Reorder even a partial set of results if their identifiers determine the call order unambiguously.
        // A missing, empty, duplicate or unknown identifier preserves the order of the entire observation.
        let ordered = messages[..start].last().and_then(|assistant| {
            if self.template == GlmTemplate::V5_2 || assistant.role() != Role::Assistant {
                return None;
            }

            let mut calls = assistant.tool_calls();
            let first = calls.next()?;
            let second = calls.next()?;
            let mut positions = HashMap::new();
            for (position, call) in [first, second].into_iter().chain(calls).enumerate() {
                let id = call.id()?;
                if id.is_empty() || positions.insert(id, position).is_some() {
                    return None;
                }
            }

            let mut ordered = vec![None; positions.len()];
            for (index, message) in messages_in_turn.clone() {
                for (part, result) in message.tool_results().enumerate() {
                    // Removing the entry makes duplicate identifiers fail just like unknown ones.
                    let position = positions.remove(result.call_id()?)?;
                    ordered[position] = Some((index, part, result));
                }
            }
            Some(ordered)
        });

        if let Some(ordered) = ordered {
            // Several results can belong to one message, even if another result now separates them.
            let mut seen = HashSet::new();
            for (index, part, result) in ordered.into_iter().flatten() {
                if seen.insert(index) {
                    rendering.add_message(index);
                }
                self.render_result(rendering, result, index, part)?;
            }
        } else {
            for (index, message) in messages_in_turn {
                rendering.add_message(index);
                for (part, result) in message.tool_results().enumerate() {
                    self.render_result(rendering, result, index, part)?;
                }
            }
        }
        Ok(())
    }

    /// Appends one tool result with its original message and part indices even when the template reorders results.
    fn render_result(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        result: &ToolResult,
        message: usize,
        part: usize,
    ) -> Result<(), RendererError> {
        rendering.begin_region(Region::Part { message, part });
        rendering.push_tokens(&[self.special_tokens.tool_response_start])?;
        for content in result.require_content(self.template.name())? {
            self.render_content(rendering, content, message)?;
        }
        rendering.push_tokens(&[self.special_tokens.tool_response_end])?;
        rendering.end_region();
        Ok(())
    }

    /// Appends content within the open region of a message part or tool result.
    fn render_content(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        content: &ContentPart,
        index: usize,
    ) -> Result<(), RendererError> {
        let Some(media) = &self.special_tokens.media else {
            rendering.push_text(content.require_text(self.template.name())?, Some(index));
            return Ok(());
        };

        match content {
            ContentPart::Text(text) => rendering.push_text(text, Some(index)),
            ContentPart::Image { token_count } => {
                rendering.push_tokens(&[media.image_start])?;
                rendering.push_media(MediaKind::Image, media.image, *token_count, index)?;
                rendering.push_tokens(&[media.image_end])?;
            }
            ContentPart::ImageGrid { .. } => {
                return Err(RendererError::InvalidConversation {
                    message: "the GLM 5.4 format has no image grids".to_string(),
                });
            }
            ContentPart::Audio { .. } => {
                return Err(RendererError::InvalidConversation {
                    message: "GLM 5.4 does not accept audio".to_string(),
                });
            }
            ContentPart::Video { frames } => {
                if frames.is_empty() || !frames.is_sorted_by_key(|frame| frame.timestamp()) {
                    return Err(RendererError::InvalidConversation {
                        message: "video timestamps must be non-empty and in presentation order".to_string(),
                    });
                }

                // Glm5NextProcessor replaces the video placeholder with a sequence of timestamped images.
                rendering.push_tokens(&[media.video_start])?;
                for frame in frames {
                    rendering.push_tokens(&[media.image_start])?;
                    rendering.push_media(MediaKind::Video, media.image, frame.token_count(), index)?;
                    rendering.push_tokens(&[media.image_end])?;
                    rendering.push_text(&format!("{:.1} seconds", frame.timestamp().as_secs_f64()), None);
                }
                rendering.push_tokens(&[media.video_end])?;
            }
        }

        Ok(())
    }

    /// Appends the declarations of `tools` to `rendering`.
    fn render_tools(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        tools: &[ToolDeclaration],
    ) -> Result<(), RendererError> {
        rendering.push_text(TOOLS_START, None);
        for (index, declaration) in tools.iter().enumerate() {
            let tool = declaration.function(self.template.name())?;
            if tool.defer_loading() == Some(true) {
                continue;
            }

            rendering.begin_region(Region::ToolDeclaration { tool: index });
            rendering.push_text(&format_tool(tool)?, None);
            rendering.end_region();
            rendering.push_text("\n", None);
        }

        rendering.push_text(TOOLS_END, None);
        rendering.push_tokens(&self.tokenizer.encode(TOOL_CALL_EXAMPLE, SpecialTokenEncoding::Parse)?)
    }

    /// Appends the parts of `message`, an assistant message whose index is `index`, to `rendering` after its role.
    /// `thinking` is whether thinking is enabled, and `keeps_reasoning` is whether the template keeps the reasoning.
    fn render_assistant_message(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        message: &Message,
        index: usize,
        thinking: bool,
        keeps_reasoning: bool,
    ) -> Result<(), RendererError> {
        let special_tokens = &self.special_tokens;

        // The template trims the entire message, including media markers. Find the first and last visible parts while
        // validating the message so that whitespace between them survives.
        let template = self.template.name();
        let open_part = message.open_part();
        let mut reasoning = None;
        let mut first_content = None;
        let mut last_content = None;
        let mut has_calls = false;
        for (part_index, part) in message.parts().iter().enumerate() {
            match part {
                MessagePart::Content(ContentPart::Text(text)) if text.trim().is_empty() => {}
                MessagePart::Content(_) if has_calls => {
                    return Err(RendererError::InvalidConversation {
                        message: format!("the {template} format has no text after a tool call of the same message"),
                    });
                }
                MessagePart::Content(_) => {
                    first_content.get_or_insert(part_index);
                    last_content = Some(part_index);
                }
                MessagePart::Commentary(_) => {
                    return Err(RendererError::InvalidConversation {
                        message: format!("the {template} format has no commentary"),
                    });
                }
                MessagePart::Reasoning(text) if text.is_empty() && open_part != Some(part_index) => {
                    // Empty reasoning renders nothing unless the model continues it.
                }
                MessagePart::Reasoning(_) if part_index > 0 => {
                    return Err(RendererError::InvalidConversation {
                        message: format!(
                            "the {template} format has no reasoning after another part of the same message"
                        ),
                    });
                }
                MessagePart::Reasoning(_) if !message.is_complete() && !thinking => {
                    return Err(RendererError::InvalidConversation {
                        message: format!(
                            "reasoning in an incomplete {template} message requires that thinking is enabled"
                        ),
                    });
                }
                MessagePart::Reasoning(text) => reasoning = Some(text.as_str()),
                MessagePart::ToolCall(_) => has_calls = true,
                MessagePart::ToolResult(_) => {}
            }
        }

        if let Some(reasoning) = reasoning.filter(|_| keeps_reasoning) {
            rendering.begin_region(Region::Part { message: index, part: 0 });
            rendering.push_tokens(&[special_tokens.think_start])?;
            rendering.set_supervised(true)?;
            rendering.push_text(reasoning, Some(index));
            if open_part != Some(0) {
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

        for (part_index, part) in message.parts().iter().enumerate() {
            match part {
                MessagePart::Content(ContentPart::Text(text)) => {
                    let mut text = text.as_str();
                    if first_content.is_none_or(|first| part_index <= first) {
                        text = text.trim_start();
                    }
                    if last_content.is_none_or(|last| part_index >= last) {
                        text = text.trim_end();
                    }
                    rendering.push_part(text, index, part_index);
                }
                MessagePart::Content(content) => {
                    // Media supplies context even in an authored assistant message.
                    rendering.set_supervised(false)?;
                    rendering.begin_region(Region::Part { message: index, part: part_index });
                    self.render_content(rendering, content, index)?;
                    rendering.end_region();
                    rendering.set_supervised(true)?;
                }
                MessagePart::ToolCall(call) => {
                    rendering.begin_region(Region::Part { message: index, part: part_index });
                    self.render_tool_call(rendering, call, index)?;
                    rendering.end_region();
                }
                MessagePart::Commentary(_) | MessagePart::Reasoning(_) | MessagePart::ToolResult(_) => {}
            }
        }

        rendering.set_supervised(false)
    }

    /// Appends `call`, a tool call of the message at `index`, to `rendering`.
    fn render_tool_call(
        &self,
        rendering: &mut RenderedConversationBuilder<'_, T>,
        call: &ToolCall,
        index: usize,
    ) -> Result<(), RendererError> {
        let special_tokens = &self.special_tokens;
        rendering.push_tokens(&[special_tokens.tool_call_start])?;
        rendering.push_text(call.name(), Some(index));

        // `ToolCall::new` validates that the arguments form an object.
        let JsonValue::Object(arguments) = call.arguments() else { unreachable!() };
        for (key, value) in arguments {
            let value = match value {
                JsonValue::String(text) => Cow::Borrowed(text.as_str()),
                _ => Cow::Owned(value.to_json(JsonFormat::Spaced)?),
            };
            rendering.push_tokens(&[special_tokens.argument_key_start])?;
            rendering.push_text(key, Some(index));
            rendering.push_tokens(&[special_tokens.argument_key_end, special_tokens.argument_value_start])?;
            rendering.push_text(&value, Some(index));
            rendering.push_tokens(&[special_tokens.argument_value_end])?;
        }
        rendering.push_tokens(&[special_tokens.tool_call_end])
    }
}

impl<T: Tokenizer> Renderer for GlmRenderer<T> {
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
        // Without a prompt, only the end of a thought identifies a response starting inside it.
        let in_thought = tokens.contains(&self.special_tokens.think_end);
        ResponseParser::new(&self.tokenizer, GlmResponseFormat::new(self.template, in_thought), &[])?.parse(tokens)
    }

    fn response_parser(&self, prompt: &RenderedConversation) -> Result<ResponseParser<'_>, RendererError> {
        // The generation prefix leaves the thought open if it ends with the token that opens it.
        let continued_tokens = prompt.continued_tokens(&self.stop_tokens);
        let prefix = &prompt.tokens()[..prompt.tokens().len() - continued_tokens.len()];
        let in_thought = prefix.last() == Some(&self.special_tokens.think_start);
        let format = GlmResponseFormat::new(self.template, in_thought).with_tools(self.declared_tools(prefix)?);
        ResponseParser::new(&self.tokenizer, format, continued_tokens)
    }
}

/// [`ResponseFormat`] shared by GLM 5.2, 5.3 and 5.4.
///
/// If the prompt opens a thought, the response starts with reasoning up to `</think>`. GLM 5.4 also allows a tool
/// call to end the thought directly. Text and tool calls follow in any order. A call starts with `<tool_call>{name}`,
/// contains `<arg_key>{key}</arg_key><arg_value>{value}</arg_value>` for each argument and ends with `</tool_call>`.
/// The role token of the next turn or `<|endoftext|>` ends the response.
#[derive(Clone, Debug, Default)]
pub struct GlmResponseFormat {
    /// Tools whose schemas determine which arguments are strings.
    tools: Vec<Tool>,

    /// Part of the response that comes next.
    state: GlmResponseState,

    /// Whether a tool call can close a thought without an explicit `</think>`.
    allows_implicit_think_end: bool,
}

impl GlmResponseFormat {
    /// Creates the response format for `template`. Set `in_thought` if the prompt opens a thought.
    /// Use [`Renderer::response_parser`] when the rendered prompt is available so the parser can also recover tool
    /// schemas and any response that the prompt continues.
    #[inline]
    pub fn new(template: GlmTemplate, in_thought: bool) -> Self {
        Self {
            tools: Vec::new(),
            state: if in_thought { GlmResponseState::Reasoning } else { GlmResponseState::Content },
            allows_implicit_think_end: template == GlmTemplate::V5_4,
        }
    }

    /// Returns this format with `tools`. An argument is a string if it is not valid JSON or if its schema accepts a
    /// string but not the type of the JSON value. The accepted types are those in `type` or, without it, in `anyOf`.
    /// A schema with neither of them (e.g., one that uses `$ref`, `oneOf` or `enum`) does not count as accepting a
    /// string.
    #[inline]
    pub fn with_tools(mut self, tools: Vec<Tool>) -> Self {
        self.tools = tools;
        self
    }
}

impl ResponseFormat for GlmResponseFormat {
    fn markers(&self) -> &[&str] {
        match &self.state {
            GlmResponseState::Reasoning if self.allows_implicit_think_end => {
                &["</think>", "<tool_call>", "<|endoftext|>", "<|user|>", "<|observation|>"]
            }
            GlmResponseState::Reasoning => &["</think>", "<|endoftext|>", "<|user|>", "<|observation|>"],
            GlmResponseState::Content => &["<tool_call>", "<|endoftext|>", "<|user|>", "<|observation|>"],
            GlmResponseState::Call(call) => call.markers(),
        }
    }

    fn process(
        &mut self,
        piece: ResponsePiece<'_>,
        range: Range<usize>,
        writer: &mut ResponseWriter,
    ) -> Result<(), RendererError> {
        match (&mut self.state, piece) {
            (_, ResponsePiece::Marker("<|endoftext|>" | "<|user|>" | "<|observation|>")) => {
                self.finish(range.start, writer)?;
                writer.end_response();
            }
            (GlmResponseState::Reasoning, ResponsePiece::Text(text)) => {
                if writer.open_part().is_none() {
                    writer.start_part(ResponsePartKind::Reasoning, range.start);
                }
                writer.push_text(text);
            }
            (GlmResponseState::Reasoning, ResponsePiece::Marker("</think>")) => {
                writer.end_part(range.end);
                self.state = GlmResponseState::Content;
            }
            (GlmResponseState::Content, ResponsePiece::Text(text)) => {
                if writer.open_part().is_none() {
                    writer.start_part(ResponsePartKind::Text, range.start);
                }
                writer.push_text(text);
            }
            (
                state @ (GlmResponseState::Reasoning | GlmResponseState::Content),
                ResponsePiece::Marker("<tool_call>"),
            ) if self.allows_implicit_think_end || matches!(state, GlmResponseState::Content) => {
                writer.end_part(range.start);
                writer.start_part(ResponsePartKind::ToolCall, range.start);
                self.state = GlmResponseState::Call(GlmToolCall::strict());
            }
            (GlmResponseState::Call(call), ResponsePiece::Text(_))
                if writer.is_partial_marker() && call.state == GlmToolCallState::Name => {}
            (GlmResponseState::Call(call), piece) => {
                call.process_piece(piece, range, writer, &self.tools)?;
                if call.is_complete() {
                    self.state = GlmResponseState::Content;
                }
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
            GlmResponseState::Reasoning => {
                return Err(RendererError::MalformedResponse {
                    message: "the reasoning at position 0 ends without `</think>`".to_string(),
                });
            }
            GlmResponseState::Content => writer.end_part(position),
            GlmResponseState::Call(call) => return call.finish(position, writer),
        }
        Ok(())
    }
}

/// Reads one GLM call after `<tool_call>` in a custom [response format](ResponseFormat).
///
/// Start a [tool call part](ResponsePartKind::ToolCall) on the opener and delegate marker selection and each following
/// piece to this parser until [`Self::is_complete`]. The parser emits the name at `<arg_key>` or `</tool_call>`, each
/// key at `</arg_key>` and each [literal](ValueDelta::Literal) at `</arg_value>`. The consumer interprets these
/// unmodified fields using its own naming and typing rules. The closing marker ends the part.
///
/// This parser ignores text between arguments and accepts a closing marker after an unpaired key. On interruption,
/// [`ResponseFormat::finish`] reports any unfinished name without closing the part. Use [`GlmResponseFormat`] for
/// strict syntax, unique arguments and the string types declared by the prompt.
#[derive(Clone, Debug, Default)]
pub struct GlmToolCall {
    /// Field or delimiter that comes next.
    state: GlmToolCallState,

    /// Contents of the open field, excluding its delimiters.
    text: String,

    /// Decoded byte of the first `<arg_key>`, or of `</tool_call>` for a call without arguments.
    arguments_start: usize,

    /// Checks for ordinary GLM responses. A custom format can leave these decisions to its consumer.
    validation: Option<GlmCallValidation>,
}

impl GlmToolCall {
    /// Starts at the first byte of the function name.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Starts a call whose arguments must match the grammar of [`GlmResponseFormat`].
    fn strict() -> Self {
        Self { validation: Some(GlmCallValidation::default()), ..Self::default() }
    }

    /// Returns whether the parser has consumed `</tool_call>`.
    #[inline]
    pub fn is_complete(&self) -> bool {
        matches!(self.state, GlmToolCallState::Complete)
    }

    /// Processes one field or delimiter. Each closing marker commits the preceding field and supplies its end offset.
    fn process_piece(
        &mut self,
        piece: ResponsePiece<'_>,
        range: Range<usize>,
        writer: &mut ResponseWriter,
        tools: &[Tool],
    ) -> Result<(), RendererError> {
        let end = writer.bytes().start;
        let bytes = end.saturating_sub(self.text.len())..end;
        match (self.state, piece) {
            (GlmToolCallState::Name | GlmToolCallState::Key | GlmToolCallState::Value, ResponsePiece::Text(text)) => {
                self.text.push_str(text)
            }
            (GlmToolCallState::Name, ResponsePiece::Marker("<arg_key>" | "</tool_call>")) => {
                if let Some(validation) = &mut self.validation {
                    validation.tool = tools.iter().position(|tool| tool.name() == self.text);
                }
                writer.push_tool_call_from(ToolCallDelta::Name(take(&mut self.text)), bytes);
                self.arguments_start = end;
                self.state = GlmToolCallState::BeforeKey;
                return self.process_piece(piece, range, writer, tools);
            }
            (GlmToolCallState::BeforeKey, ResponsePiece::Marker("<arg_key>")) => self.state = GlmToolCallState::Key,
            (GlmToolCallState::Key, ResponsePiece::Marker("</arg_key>")) => {
                if let Some(validation) = &mut self.validation {
                    validation.key.clone_from(&self.text);
                }
                writer.push_tool_call_from(ToolCallDelta::Argument(take(&mut self.text)), bytes);
                self.state = GlmToolCallState::BeforeValue;
            }
            (GlmToolCallState::BeforeValue, ResponsePiece::Marker("<arg_value>")) => {
                self.state = GlmToolCallState::Value
            }
            (GlmToolCallState::Value, ResponsePiece::Marker("</arg_value>")) => {
                let text = take(&mut self.text);
                let string =
                    self.validation.as_mut().is_some_and(|validation| validation.commit_argument(tools, &text));
                if string {
                    writer.push_tool_call_from(ToolCallDelta::Value(ValueDelta::StringStart), bytes.start..bytes.start);
                    if !text.is_empty() {
                        writer.push_tool_call_from(ToolCallDelta::Value(ValueDelta::StringContent(text)), bytes);
                    }
                    writer.push_tool_call_from(ToolCallDelta::Value(ValueDelta::StringEnd), end..end);
                } else {
                    writer.push_tool_call_from(ToolCallDelta::Value(ValueDelta::Literal(text)), bytes);
                }
                self.state = GlmToolCallState::BeforeKey;
            }
            (GlmToolCallState::BeforeKey | GlmToolCallState::BeforeValue, ResponsePiece::Marker("</tool_call>")) => {
                if let Some(validation) = &self.validation {
                    if self.state == GlmToolCallState::BeforeValue {
                        return Err(RendererError::MalformedResponse {
                            message: format!("unexpected control token at position {}", range.start),
                        });
                    }
                    // Delay this error until the closing marker, when the complete parser validates the call.
                    if validation.repeated {
                        let start = writer.part_start();
                        return Err(RendererError::MalformedResponse {
                            message: format!("the tool call at position {start} has a repeated key"),
                        });
                    }
                }
                writer.annotate_arguments(self.arguments_start..end, ArgumentSyntax::Native);
                writer.end_part(range.end);
                self.state = GlmToolCallState::Complete;
            }
            (GlmToolCallState::BeforeKey | GlmToolCallState::BeforeValue, ResponsePiece::Text(_)) => {
                if self.validation.is_some() {
                    let next = if self.state == GlmToolCallState::BeforeKey { "<arg_key>" } else { "<arg_value>" };
                    return Err(RendererError::MalformedResponse {
                        message: format!("expected `{next}` at position {}", range.start),
                    });
                }
            }
            (GlmToolCallState::Complete, ResponsePiece::Text(_)) => {
                return Err(RendererError::MalformedResponse {
                    message: format!("unexpected text at position {}", range.start),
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
}

impl ResponseFormat for GlmToolCall {
    fn markers(&self) -> &[&str] {
        match self.state {
            GlmToolCallState::Value => &["</arg_value>"],
            _ if self.validation.is_some() => &[
                "<tool_call>",
                "</tool_call>",
                "<arg_key>",
                "</arg_key>",
                "<arg_value>",
                "</arg_value>",
                "<|endoftext|>",
                "<|user|>",
                "<|observation|>",
            ],
            GlmToolCallState::Name | GlmToolCallState::BeforeKey => &["<arg_key>", "</tool_call>"],
            GlmToolCallState::Key => &["</arg_key>"],
            GlmToolCallState::BeforeValue => &["<arg_value>", "</tool_call>"],
            GlmToolCallState::Complete => &[],
        }
    }

    fn process(
        &mut self,
        piece: ResponsePiece<'_>,
        range: Range<usize>,
        writer: &mut ResponseWriter,
    ) -> Result<(), RendererError> {
        if writer.is_partial_marker() {
            return Ok(());
        }

        if writer.open_part().is_none() && self.state == GlmToolCallState::Name {
            writer.start_part(ResponsePartKind::ToolCall, range.start);
        }

        self.process_piece(piece, range, writer, &[])
    }

    fn finish(&mut self, position: usize, writer: &mut ResponseWriter) -> Result<(), RendererError> {
        let _ = position;
        if self.is_complete() {
            return Ok(());
        }

        if self.validation.is_some() && !writer.is_interrupted() {
            let start = writer.part_start();
            return Err(RendererError::MalformedResponse {
                message: format!("the tool call at position {start} ends without `</tool_call>`"),
            });
        }

        if self.state == GlmToolCallState::Name && !self.text.is_empty() {
            let end = writer.bytes().start;
            let bytes = end.saturating_sub(self.text.len())..end;
            writer.interrupt_tool_call(take(&mut self.text), bytes);
        } else {
            writer.end(ResponseEnd::Interrupted { tool_name: None });
        }

        Ok(())
    }
}

/// How the last message affects the next turn.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum TurnState {
    /// The turn ended, or there is none yet.
    Closed,

    /// The last message is a complete authored assistant message, which the role token of the next turn ends.
    Answered,

    /// The model sampled this stop token.
    Stopped(TokenId),

    /// Sampling stopped without a stop token.
    Unfinished,

    /// The last message is incomplete, so the model continues it.
    Incomplete,
}

/// Identifiers of the special tokens of the GLM format.
#[derive(Copy, Clone, Debug)]
struct GlmSpecialTokens {
    /// First token of every conversation, `[gMASK]`.
    mask: TokenId,

    /// Second token of every conversation, `<sop>`.
    sequence_start: TokenId,

    /// End of text, `<|endoftext|>`, which stops sampling.
    end_of_text: TokenId,

    /// Start of a system turn, `<|system|>`.
    system: TokenId,

    /// Start of a user turn, `<|user|>`, which stops sampling.
    user: TokenId,

    /// Start of an assistant turn, `<|assistant|>`.
    assistant: TokenId,

    /// Start of a turn with tool results, `<|observation|>`, which stops sampling.
    observation: TokenId,

    /// Start of the reasoning, `<think>`.
    think_start: TokenId,

    /// End of the reasoning, `</think>`.
    think_end: TokenId,

    /// Start of a tool call, `<tool_call>`.
    tool_call_start: TokenId,

    /// End of a tool call, `</tool_call>`.
    tool_call_end: TokenId,

    /// Start of the name of an argument, `<arg_key>`.
    argument_key_start: TokenId,

    /// End of the name of an argument, `</arg_key>`.
    argument_key_end: TokenId,

    /// Start of the value of an argument, `<arg_value>`.
    argument_value_start: TokenId,

    /// End of the value of an argument, `</arg_value>`.
    argument_value_end: TokenId,

    /// Start of a tool result, `<tool_response>`.
    tool_response_start: TokenId,

    /// End of a tool result, `</tool_response>`.
    tool_response_end: TokenId,

    /// Vision markers for GLM 5.4.
    media: Option<GlmMediaTokens>,
}

/// Markers enclosing an image or a series of timestamped video frames.
#[derive(Copy, Clone, Debug)]
struct GlmMediaTokens {
    /// Start of an image or frame.
    image_start: TokenId,

    /// Placeholder for each vision feature.
    image: TokenId,

    /// End of an image or frame.
    image_end: TokenId,

    /// Start of a video.
    video_start: TokenId,

    /// End of a video.
    video_end: TokenId,
}

/// State of a [`GlmResponseFormat`].
#[derive(Clone, Debug, Default)]
enum GlmResponseState {
    /// Reasoning before `</think>`.
    Reasoning,

    /// Text, or the start of a tool call, after the reasoning.
    #[default]
    Content,

    /// Name and arguments after `<tool_call>`.
    Call(GlmToolCall),
}

/// Field being collected or marker expected by a [`GlmToolCall`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
enum GlmToolCallState {
    /// Collecting the function name up to the first `<arg_key>` or `</tool_call>`.
    #[default]
    Name,

    /// Waiting for `<arg_key>` or `</tool_call>` after the name or a complete argument.
    BeforeKey,

    /// Collecting the argument name between `<arg_key>` and `</arg_key>`.
    Key,

    /// Waiting for `<arg_value>` after the key. Only the permissive parser accepts `</tool_call>` here.
    BeforeValue,

    /// Collecting the literal argument value up to `</arg_value>`. Other markers are part of the value.
    Value,

    /// The parser has consumed `</tool_call>` and ended the tool call part.
    Complete,
}

/// State needed for unique keys and schema lookup in a strict call. The parser never retains previous values.
#[derive(Clone, Debug, Default)]
struct GlmCallValidation {
    /// Position of the function in the declared tools.
    tool: Option<usize>,

    /// Key of the current argument.
    key: String,

    /// Names of the preceding arguments.
    keys: HashSet<String>,

    /// Whether the call has repeated a key.
    repeated: bool,
}

impl GlmCallValidation {
    /// Commits the key and returns whether its schema requires preserving `text` as a string.
    fn commit_argument(&mut self, tools: &[Tool], text: &str) -> bool {
        let key = take(&mut self.key);
        let schema = self.tool.and_then(|index| tools[index].parameters().get("properties")?.get(&key));
        self.repeated |= !self.keys.insert(key);

        // GLM writes strings without quotes. Keep the original text unless the schema accepts its non-string value.
        let Some(schema) = schema.filter(|schema| accepts_type(schema, "string")) else { return false };
        let types: &[&str] = match JsonValue::parse(text) {
            Ok(JsonValue::Null) => &["null"],
            Ok(JsonValue::Boolean(_)) => &["boolean"],
            Ok(JsonValue::Integer(_)) => &["integer", "number"],
            Ok(JsonValue::Float(_)) => &["number"],
            Ok(JsonValue::Array(_)) => &["array"],
            Ok(JsonValue::Object(_)) => &["object"],
            Ok(JsonValue::String(_)) | Err(_) => return true,
        };
        !types.iter().any(|name| accepts_type(schema, name))
    }
}

/// Formats the declaration of `tool`, preserving the key order in each schema.
fn format_tool(tool: &Tool) -> Result<String, JsonError> {
    let mut json = String::from(r#"{"name": "#);
    write_string(tool.name(), &mut json);
    json.push_str(r#", "description": "#);
    write_string(tool.description(), &mut json);
    json.push_str(r#", "parameters": "#);
    tool.parameters().write_json(JsonFormat::Spaced, &mut json)?;
    if let Some(schema) = tool.return_schema() {
        json.push_str(r#", "response": "#);
        schema.write_json(JsonFormat::Spaced, &mut json)?;
    }
    json.push('}');
    Ok(json)
}

/// Returns whether `schema` accepts `type`. Besides a JSON schema, `schema` can be the value of its `type` or `anyOf`,
/// which is the name of a type or a list.
fn accepts_type(schema: &JsonValue, r#type: &str) -> bool {
    match schema {
        JsonValue::String(name) => name == r#type,
        JsonValue::Array(schemas) => schemas.iter().any(|schema| accepts_type(schema, r#type)),
        _ => schema
            .get("type")
            .or_else(|| schema.get("anyOf"))
            .is_some_and(|schema| accepts_type(schema, r#type)),
    }
}

#[cfg(test)]
mod tests {
    use std::env::var;
    use std::path::Path;
    use std::slice::from_ref;
    use std::time::Duration;

    use pretty_assertions::assert_eq;
    use serde_json::json;

    use crate::renderers::conversations::{ResponseTokens, ToolNamespace, Turn, VideoFrame, VideoTimestamp};
    use crate::renderers::responses::{ResponseDelta, ResponseTextParser};
    use crate::renderers::tests::{
        CheckedRenderer, TestTokenizer, assert_continued, assert_labels, assert_origins, assert_parsed_regions,
        assert_response_regions, assert_resumed, assert_sampled_response, assert_streamed, final_message, object,
        rendered, supervised_tokens, tokens,
    };
    use crate::{HuggingFaceTokenizer, StreamingProcessor, TokenizerError};

    use super::*;

    /// Special tokens of the format, in the order of their identifiers in the tokenizers of these tests.
    const FORMAT_TOKENS: [&str; 17] = [
        "<|endoftext|>",
        "[gMASK]",
        "<sop>",
        "<|system|>",
        "<|user|>",
        "<|assistant|>",
        "<|observation|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<arg_key>",
        "</arg_key>",
        "<arg_value>",
        "</arg_value>",
        "<tool_response>",
        "</tool_response>",
    ];

    /// Additional markers for the vision template.
    const MEDIA_TOKENS: [&str; 6] =
        ["<|begin_of_image|>", "<|image|>", "<|end_of_image|>", "<|begin_of_video|>", "<|video|>", "<|end_of_video|>"];

    /// Start of a conversation with the default effort.
    const START: &str = "[gMASK]<sop><|system|>Reasoning Effort: Max";

    /// Returns a renderer with one token per ordinary byte and separate special tokens.
    fn renderer() -> CheckedRenderer<GlmRenderer<TestTokenizer>> {
        renderer_for(GlmTemplate::V5_2)
    }

    /// Returns a renderer with the special tokens required by `template`.
    fn renderer_for(template: GlmTemplate) -> CheckedRenderer<GlmRenderer<TestTokenizer>> {
        let mut tokens = FORMAT_TOKENS.to_vec();
        if template == GlmTemplate::V5_4 {
            tokens.extend(MEDIA_TOKENS);
        }
        CheckedRenderer(GlmRenderer::new(TestTokenizer::new(&tokens), template).unwrap())
    }

    /// Loads the release tokenizer shared by the release parity tests.
    fn release_renderer(template: GlmTemplate) -> CheckedRenderer<GlmRenderer<HuggingFaceTokenizer>> {
        let directory = var(match template {
            GlmTemplate::V5_2 => "RYFT_GLM_5_2_RELEASE_DIRECTORY",
            GlmTemplate::V5_3 => "RYFT_GLM_5_3_RELEASE_DIRECTORY",
            GlmTemplate::V5_4 => "RYFT_GLM_5_4_RELEASE_DIRECTORY",
        })
        .unwrap();
        let tokenizer = HuggingFaceTokenizer::from_file(Path::new(&directory).join("tokenizer.json")).unwrap();
        let renderer =
            GlmRenderer::new(tokenizer.with_special_tokens(template.special_tokens()).unwrap(), template).unwrap();
        assert_eq!(renderer.stop_tokens(), &[154820, 154827, 154829]);
        CheckedRenderer(renderer)
    }

    /// Checks GLM 5.3 and 5.4 against their published templates at revisions `ba32f8c19c87` and `e123c583d8ce`.
    fn assert_reasoning_and_tool_order(renderer: &CheckedRenderer<GlmRenderer<HuggingFaceTokenizer>>) {
        let conversation = Conversation::new(vec![
            Message::text(Role::User, "A"),
            Message::new(Role::Assistant).with_reasoning("Hm").with_text("B"),
            Message::text(Role::User, "C"),
        ])
        .with_reasoning_effort(ReasoningEffort::Named("low".to_string()));
        let prompt = renderer.render_prompt(&conversation).unwrap();
        assert_eq!(
            prompt.tokens(),
            &[
                154822, 154824, 154826, 25062, 287, 29905, 371, 25, 12035, 154827, 32, 154828, 154841, 39, 76, 154842,
                33, 154827, 34, 154828, 154841,
            ],
        );

        let sampled = tokens(renderer.tokenizer(), "Hm</think>Yes<|user|>");
        let (message, _) = renderer.response_parser(&prompt).unwrap().parse(&sampled).unwrap();
        assert_eq!(message, Message::new(Role::Assistant).with_reasoning("Hm").with_text("Yes"));
        assert_eq!(renderer.parse(&sampled), Ok(message));

        let assistant = Message::new(Role::Assistant)
            .with_tool_call(ToolCall::new("b", object(vec![])).unwrap().with_id("b"))
            .with_tool_call(ToolCall::new("a", object(vec![])).unwrap().with_id("a"));
        let conversation = Conversation::new(vec![
            Message::text(Role::User, "A"),
            assistant,
            Message::new(Role::Tool).with_tool_result(ToolResult::new("1").with_call_id("a")),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("2").with_call_id("b")),
        ]);
        let prompt = renderer.render_prompt(&conversation).unwrap();
        assert_eq!(
            prompt.tokens(),
            &[
                154822, 154824, 154826, 25062, 287, 29905, 371, 25, 7487, 154827, 32, 154828, 154841, 154842, 154843,
                65, 154844, 154843, 64, 154844, 154829, 154845, 17, 154846, 154845, 16, 154846, 154828, 154841,
            ],
        );
    }

    /// Returns a tool `weather` whose argument `city` is a string and whose argument `days` is an integer.
    fn weather_tool() -> Tool {
        let parameters =
            JsonValue::parse(r#"{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}}}"#);
        Tool::new("weather").with_description("Weather — \"now\".").with_parameters(parameters.unwrap())
    }

    /// Returns a call of [`weather_tool`].
    fn weather_call() -> ToolCall {
        ToolCall::new("weather", JsonValue::parse(r#"{"city":"Paris","days":2}"#).unwrap()).unwrap()
    }

    /// Returns a tool interaction with reasoning, whose tool messages have two results.
    fn tool_conversation() -> Conversation {
        Conversation::new(vec![
            Message::text(Role::System, " Be brief. "),
            Message::text(Role::User, " Paris? "),
            Message::new(Role::Assistant)
                .with_reasoning(" Find it. ")
                .with_text("  Let me look. ")
                .with_tool_call(weather_call())
                .with_tool_call(ToolCall::new("time", object(vec![])).unwrap()),
            Message::new(Role::Tool).with_tool_result(ToolResult::new(" Sunny ")),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("Noon")),
            Message::text(Role::Assistant, "Sunny at noon."),
        ])
        .with_tool(weather_tool())
    }

    #[test]
    fn test_glm_template_maximum_sequence_length() {
        for template in [GlmTemplate::V5_2, GlmTemplate::V5_3, GlmTemplate::V5_4] {
            assert_eq!(template.maximum_sequence_length(), 1_048_576);
        }
    }

    #[test]
    fn test_glm_template_special_tokens() {
        assert_eq!(GlmTemplate::V5_2.special_tokens(), &FORMAT_TOKENS[7..]);
        assert_eq!(GlmTemplate::V5_3.special_tokens(), GlmTemplate::V5_2.special_tokens());
        let mut markers = GlmTemplate::V5_3.special_tokens().to_vec();
        markers.extend(["<|image|>", "<|video|>"]);
        assert_eq!(GlmTemplate::V5_4.special_tokens(), markers);
    }

    #[test]
    fn test_glm_response_format_implicit_think_end() {
        // The GLM 5.4 response template also ends reasoning at the start of a call.
        let renderer = renderer_for(GlmTemplate::V5_4);
        let response = "Hm<tool_call>f</tool_call><|observation|>";
        let call = ToolCall::new("f", object(vec![])).unwrap();
        let message = Message::new(Role::Assistant).with_reasoning("Hm").with_tool_call(call);
        assert_streamed(
            renderer.tokenizer(),
            GlmResponseFormat::new(GlmTemplate::V5_4, true),
            response,
            &message,
            &[ToolCallDelta::Name("f".to_string())],
        );

        let conversation = Conversation::new(vec![Message::text(Role::User, "A")]);
        let prompt = renderer.render_prompt(&conversation).unwrap();
        let tokens = tokens(renderer.tokenizer(), response);
        let (parsed, regions) = renderer.response_parser(&prompt).unwrap().parse(&tokens).unwrap();
        assert_eq!(parsed, message);
        assert_eq!(
            regions.entries(),
            &[(0..2, Region::Part { message: 0, part: 0 }), (2..5, Region::Part { message: 0, part: 1 })],
        );

        let renderer = renderer_for(GlmTemplate::V5_3);
        let prompt = renderer.render_prompt(&conversation).unwrap();
        assert!(matches!(
            renderer.response_parser(&prompt).unwrap().parse(&tokens),
            Err(RendererError::MalformedResponse { message }) if message == "unexpected control token at position 2",
        ));
    }

    #[test]
    fn test_glm_renderer_new() {
        GlmRenderer::new(TestTokenizer::new(&FORMAT_TOKENS), GlmTemplate::V5_2).unwrap();

        for missing in FORMAT_TOKENS {
            let special_tokens = FORMAT_TOKENS.iter().copied().filter(|token| *token != missing).collect::<Vec<_>>();
            assert!(matches!(
                GlmRenderer::new(TestTokenizer::new(&special_tokens), GlmTemplate::V5_2),
                Err(RendererError::MissingSpecialToken { token }) if token == missing,
            ));
        }

        for missing in MEDIA_TOKENS {
            let tokens =
                FORMAT_TOKENS.into_iter().chain(MEDIA_TOKENS).filter(|token| *token != missing).collect::<Vec<_>>();
            assert!(matches!(
                GlmRenderer::new(TestTokenizer::new(&tokens), GlmTemplate::V5_4),
                Err(RendererError::MissingSpecialToken { token }) if token == missing,
            ));
        }

        // The release does not flag all tokens of the format as special.
        let markers = GlmTemplate::V5_2.special_tokens();
        let added_tokens = FORMAT_TOKENS
            .iter()
            .enumerate()
            .map(|(id, token)| json!({"id": id, "content": token, "special": !markers.contains(token)}))
            .collect::<Vec<_>>();
        let definition = json!({
            "added_tokens": added_tokens,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
            "decoder": {"type": "ByteLevel"},
            "model": {"type": "BPE", "vocab": {}, "merges": []},
        });
        let tokenizer = HuggingFaceTokenizer::from_json(&definition.to_string()).unwrap();
        assert!(matches!(
            GlmRenderer::new(tokenizer.clone(), GlmTemplate::V5_2),
            Err(RendererError::MissingSpecialToken { token }) if token == "<think>",
        ));
        assert!(
            GlmRenderer::new(
                tokenizer.with_special_tokens(GlmTemplate::V5_2.special_tokens()).unwrap(),
                GlmTemplate::V5_2
            )
            .is_ok()
        );
    }

    #[test]
    fn test_glm_renderer_with_preserve_reasoning() {
        let conversation = Conversation::new(vec![
            Message::text(Role::User, "A"),
            Message::new(Role::Assistant).with_reasoning("Hm").with_text("B"),
            Message::text(Role::User, "C"),
            Message::new(Role::Assistant).with_reasoning("Oh").with_text("D"),
        ]);

        // The model did not sample the end of the thought that the template empties.
        let renderer = renderer();
        assert!(!renderer.preserve_reasoning());
        assert_eq!(
            renderer.render(&conversation),
            rendered(
                renderer.tokenizer(),
                &[
                    (START, false),
                    ("<|user|>A<|assistant|><think></think>", false),
                    ("B<|user|>", true),
                    ("C<|assistant|><think>", false),
                    ("Oh</think>D<|user|>", true),
                ],
                Vec::new(),
            ),
        );

        let renderer = CheckedRenderer(renderer.0.with_preserve_reasoning(true));
        assert!(renderer.preserve_reasoning());
        assert_eq!(
            renderer.render(&conversation),
            rendered(
                renderer.tokenizer(),
                &[
                    (START, false),
                    ("<|user|>A<|assistant|><think>", false),
                    ("Hm</think>B<|user|>", true),
                    ("C<|assistant|><think>", false),
                    ("Oh</think>D<|user|>", true),
                ],
                Vec::new(),
            ),
        );
    }

    #[test]
    fn test_glm_renderer_tokenizer() {
        assert_eq!(renderer().tokenizer().vocabulary_size(), 273);
    }

    #[test]
    fn test_glm_renderer_template() {
        for template in [GlmTemplate::V5_2, GlmTemplate::V5_3, GlmTemplate::V5_4] {
            assert_eq!(renderer_for(template).template(), template);
        }
    }

    #[test]
    fn test_glm_renderer_preserve_reasoning() {
        let renderer = renderer().0;
        assert!(!renderer.preserve_reasoning());
        assert!(renderer.with_preserve_reasoning(true).preserve_reasoning());
    }

    #[test]
    fn test_glm_renderer_maximum_sequence_length() {
        for template in [GlmTemplate::V5_2, GlmTemplate::V5_3, GlmTemplate::V5_4] {
            assert_eq!(renderer_for(template).maximum_sequence_length(), template.maximum_sequence_length());
        }
    }

    #[test]
    fn test_glm_renderer_render() {
        let renderer = renderer();
        assert_eq!(
            renderer.render(&tool_conversation()),
            rendered(
                renderer.tokenizer(),
                &[
                    (START, false),
                    (
                        concat!(
                            "<|system|>\n# Tools\n\n",
                            "You may call one or more functions to assist with the user query.\n\n",
                            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
                            r#"{"name": "weather", "description": "Weather — \"now\".", "parameters": "#,
                            r#"{"type": "object", "properties": {"city": {"type": "string"}, "#,
                            r#""days": {"type": "integer"}}}}"#,
                            "\n</tools>\n\n",
                            "For each function call, output the function name and arguments within the following XML ",
                            "format:\n",
                            "<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}",
                            "</arg_value><arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...",
                            "</tool_call>",
                        ),
                        false,
                    ),
                    ("<|system|> Be brief. <|user|> Paris? <|assistant|><think>", false),
                    (
                        " Find it. </think>Let me look.<tool_call>weather<arg_key>city</arg_key>\
                        <arg_value>Paris</arg_value><arg_key>days</arg_key><arg_value>2</arg_value></tool_call>\
                        <tool_call>time</tool_call><|observation|>",
                        true,
                    ),
                    (
                        "<tool_response> Sunny </tool_response><tool_response>Noon</tool_response><|assistant|><think>",
                        false,
                    ),
                    ("</think>Sunny at noon.<|user|>", true),
                ],
                Vec::new(),
            ),
        );

        // One message can hold the results of all calls.
        let results = Message::new(Role::Tool)
            .with_tool_result(ToolResult::new("A"))
            .with_tool_result(ToolResult::new("B").with_name("f").with_call_id("c"));
        assert_eq!(
            renderer.render(&Conversation::new(vec![results])),
            rendered(
                renderer.tokenizer(),
                &[
                    (START, false),
                    ("<|observation|><tool_response>A</tool_response><tool_response>B</tool_response>", false),
                ],
                Vec::new(),
            ),
        );
        assert_eq!(
            renderer.render(&Conversation::default()),
            rendered(renderer.tokenizer(), &[(START, false)], Vec::new()),
        );
    }

    #[test]
    fn test_glm_renderer_render_reasoning_effort() {
        let renderer = renderer();
        let conversation =
            Conversation::new(vec![Message::text(Role::User, "Hi"), Message::text(Role::Assistant, "A")]);
        for (effort, prefix) in [("max", START), ("high", "[gMASK]<sop><|system|>Reasoning Effort: High")] {
            let conversation = conversation.clone().with_reasoning_effort(ReasoningEffort::Named(effort.to_string()));
            assert_eq!(
                renderer.render(&conversation),
                rendered(
                    renderer.tokenizer(),
                    &[(prefix, false), ("<|user|>Hi<|assistant|><think>", false), ("</think>A<|user|>", true)],
                    Vec::new(),
                ),
            );
        }

        // Without thinking, the prompt ends the thought. The template still renders reasoning.
        let conversation = conversation
            .with_message(Message::new(Role::Assistant).with_reasoning("Hm").with_text("B"))
            .with_reasoning_effort(ReasoningEffort::Named("none".to_string()));
        assert_eq!(
            renderer.render(&conversation),
            rendered(
                renderer.tokenizer(),
                &[
                    ("[gMASK]<sop><|user|>Hi<|assistant|><think></think>", false),
                    ("A", true),
                    ("<|assistant|><think>", false),
                    ("Hm</think>B<|user|>", true),
                ],
                Vec::new(),
            ),
        );

        for effort in [ReasoningEffort::Named("medium".to_string()), ReasoningEffort::Value(0.5)] {
            assert!(matches!(
                renderer.render(&Conversation::default().with_reasoning_effort(effort)),
                Err(RendererError::InvalidConversation { message })
                    if message == "the GLM 5.2 reasoning effort must be `none`, `high` or `max`",
            ));
        }
    }

    #[test]
    fn test_glm_renderer_render_assistant_messages() {
        let renderer = renderer();
        let text = |text: &str| ContentPart::Text(text.to_string());
        let arguments = object(vec![
            ("s", JsonValue::String(" a\n\"b\" ".to_string())),
            ("e", JsonValue::String(String::new())),
            ("n", JsonValue::Null),
            ("l", JsonValue::Array(vec![JsonValue::Float(1.0), JsonValue::String("é".to_string())])),
            ("o", object(vec![("k", JsonValue::Boolean(true))])),
        ]);
        let call = ToolCall::new("f", arguments).unwrap();
        let assistant = Message::new(Role::Assistant);
        for (message, expected) in [
            // The template trims the parts of the text together, and it does not trim the reasoning.
            (
                assistant
                    .clone()
                    .with_reasoning("\nHm\n")
                    .with_content_part(text(" "))
                    .with_content_part(text(" A "))
                    .with_content_part(text(" "))
                    .with_content_part(text(" B "))
                    .with_content_part(text("\n")),
                "\nHm\n</think>A   B<|user|>",
            ),
            // Blank text and empty reasoning render nothing, even in places where other text is an error.
            (assistant.clone().with_content_part(text(" ")), "</think><|user|>"),
            (
                assistant.clone().with_reasoning("").with_tool_call(call.clone()).with_reasoning("").with_text(" "),
                "</think><tool_call>f<arg_key>s</arg_key><arg_value> a\n\"b\" </arg_value><arg_key>e</arg_key>\
                <arg_value></arg_value><arg_key>n</arg_key><arg_value>null</arg_value><arg_key>l</arg_key>\
                <arg_value>[1.0, \"é\"]</arg_value><arg_key>o</arg_key><arg_value>{\"k\": true}</arg_value>\
                </tool_call><|observation|>",
            ),
        ] {
            assert_eq!(
                renderer.render(&Conversation::new(vec![message])),
                rendered(
                    renderer.tokenizer(),
                    &[(START, false), ("<|assistant|><think>", false), (expected, true)],
                    Vec::new(),
                ),
            );
        }

        // Empty reasoning has no region, and the model sampled its end even before the last user message.
        let conversation =
            Conversation::new(vec![assistant.with_reasoning("").with_text("A"), Message::text(Role::User, "B")]);
        let aligned = renderer.render_with_alignment(&conversation).unwrap();
        assert_eq!(
            Ok(aligned.output().rendered().clone()),
            rendered(
                renderer.tokenizer(),
                &[(START, false), ("<|assistant|><think>", false), ("</think>A<|user|>", true), ("B", false)],
                Vec::new(),
            ),
        );
        assert_labels(
            renderer.tokenizer(),
            aligned.output().rendered(),
            aligned.output().regions(),
            &[
                ("<|system|>Reasoning Effort: Max", Region::Setting),
                ("A", Region::Part { message: 0, part: 1 }),
                ("B", Region::Part { message: 1, part: 0 }),
            ],
        );

        // Only the role tokens that stop sampling are supervised after an assistant message.
        let conversation = Conversation::new(vec![
            Message::text(Role::Assistant, "A"),
            Message::text(Role::System, "B"),
            Message::text(Role::Assistant, "C"),
            Message::text(Role::Assistant, "D"),
        ]);
        assert_eq!(
            renderer.render(&conversation),
            rendered(
                renderer.tokenizer(),
                &[
                    (START, false),
                    ("<|assistant|><think>", false),
                    ("</think>A", true),
                    ("<|system|>B<|assistant|><think>", false),
                    ("</think>C", true),
                    ("<|assistant|><think>", false),
                    ("</think>D<|user|>", true),
                ],
                Vec::new(),
            ),
        );
    }

    #[test]
    fn test_glm_renderer_render_sampled_tokens() {
        let renderer = renderer();
        let tokenizer = renderer.tokenizer();
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        let prompt = renderer.render_prompt(&conversation).unwrap();
        let call = tokens(tokenizer, "Hm</think> <tool_call>f</tool_call><|observation|>");
        let conversation = conversation
            .with_message(Message::new(Role::Assistant).with_sampled_tokens(call.clone()))
            .with_message(Message::new(Role::Tool).with_tool_result(ToolResult::new("done")));

        // The turn of the results starts with the token that the model sampled.
        let next_prompt = renderer.render_prompt(&conversation).unwrap();
        assert_sampled_response(&next_prompt, &prompt, &call, 0);
        assert_eq!(
            &next_prompt.tokens()[prompt.tokens().len() + call.len()..],
            tokens(tokenizer, "<tool_response>done</tool_response><|assistant|><think>"),
        );

        // Sampled tokens keep their reasoning before the last user message.
        let answer = tokens(tokenizer, "</think>Bye<|user|>");
        let conversation = conversation
            .with_message(Message::new(Role::Assistant).with_sampled_tokens(answer.clone()))
            .with_message(Message::text(Role::User, "A"));
        let rendered = renderer.render(&conversation).unwrap();
        assert_sampled_response(&rendered, &prompt, &call, 0);
        assert_sampled_response(&rendered, &next_prompt, &answer, 1);
        assert_eq!(supervised_tokens(&rendered), [call, answer].concat());
        assert_eq!(&rendered.tokens()[rendered.sampled_spans()[1].end..], tokens(tokenizer, "A"));

        // A message with another role than the sampled one starts its own turn.
        let sampled = tokens(tokenizer, "</think>A<|user|>");
        let conversation = Conversation::new(vec![
            Message::text(Role::User, "Hi"),
            Message::new(Role::Assistant).with_sampled_tokens(sampled.clone()),
            Message::text(Role::System, "B"),
        ]);
        let rendered = renderer.render(&conversation).unwrap();
        assert_sampled_response(&rendered, &prompt, &sampled, 0);
        assert_eq!(&rendered.tokens()[rendered.sampled_spans()[0].end..], tokens(tokenizer, "<|system|>B"));
    }

    #[test]
    fn test_glm_renderer_render_response_tokens_unfinished() {
        let renderer = renderer();
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        let base = renderer.render_prompt(&conversation).unwrap();
        let prefix = Message::text(Role::Assistant, "A").with_is_complete(false);
        let prompt = renderer.render_prompt(&conversation.clone().with_message(prefix)).unwrap();

        // Only the authored prefix closes the thought. The next user turn must not close it again.
        let sampled = tokens(renderer.tokenizer(), "B");
        let response_tokens = ResponseTokens::from_prompts(&base, &prompt, sampled.clone()).unwrap();
        let conversation = conversation
            .with_message(Message::new(Role::Assistant).with_response_tokens(response_tokens))
            .with_message(Message::text(Role::User, "Go on"));
        let rendered = renderer.render(&conversation).unwrap();
        assert_sampled_response(&rendered, &prompt, &sampled, 0);
        assert_eq!(
            &rendered.tokens()[rendered.sampled_spans()[0].end..],
            tokens(renderer.tokenizer(), "<|user|>Go on"),
        );
    }

    #[test]
    fn test_glm_renderer_render_sampled_tokens_unfinished() {
        let renderer = renderer();
        let tokenizer = renderer.tokenizer();
        let user = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        let without_thinking = user.clone().with_reasoning_effort(ReasoningEffort::Named("none".to_string()));
        for (conversation, sampled, end) in [
            (&user, "Hm", "</think><|user|>Go on"),
            (&user, "Hm</think>A", "<|user|>Go on"),
            // A stop token inside the thought already ends the response.
            (&user, "Hm<|user|>", "Go on"),
            (&without_thinking, "A", "<|user|>Go on"),
        ] {
            let prompt = renderer.render_prompt(conversation).unwrap();
            let sampled = tokens(tokenizer, sampled);
            let conversation = conversation
                .clone()
                .with_message(Message::new(Role::Assistant).with_sampled_tokens(sampled.clone()));

            // An unfinished response ends at the last sampled token.
            let rendered = renderer.render(&conversation).unwrap();
            assert_sampled_response(&rendered, &prompt, &sampled, 0);
            assert_eq!(rendered.tokens().len(), prompt.tokens().len() + sampled.len());

            // A later message ends the response with context.
            let conversation = conversation.with_message(Message::text(Role::User, "Go on"));
            let rendered = renderer.render(&conversation).unwrap();
            assert_sampled_response(&rendered, &prompt, &sampled, 0);
            assert_eq!(supervised_tokens(&rendered), sampled);
            assert_eq!(&rendered.tokens()[rendered.sampled_spans()[0].end..], tokens(tokenizer, end));
        }
    }

    #[test]
    fn test_glm_renderer_render_sampled_tokens_errors() {
        let renderer = renderer();
        let sampled =
            |text: &str| Message::new(Role::Assistant).with_sampled_tokens(tokens(renderer.tokenizer(), text));
        for (messages, expected) in [
            (
                vec![sampled("</think>A<|endoftext|>"), Message::text(Role::User, "Hi")],
                "the `user` message at index 1 follows sampled tokens that end the conversation with `<|endoftext|>`",
            ),
            (
                vec![sampled("Hm"), sampled("A")],
                "the response in the `assistant` message at index 1 follows sampled tokens that do not end with a stop \
                token",
            ),
            (
                vec![sampled("Hm"), Message::text(Role::Assistant, "A").with_is_complete(false)],
                "the response in the `assistant` message at index 1 follows sampled tokens that do not end with a stop \
                token",
            ),
            (
                vec![sampled("</think>A<|user|>B")],
                "the sampled tokens of the `assistant` message at index 0 continue after the stop token `<|user|>` at \
                position 2",
            ),
        ] {
            assert!(matches!(
                renderer.render(&Conversation::new(messages)),
                Err(RendererError::InvalidConversation { message }) if message == expected,
            ));
        }
    }

    #[test]
    fn test_glm_renderer_render_literal_text() {
        // Text that spells special tokens is encoded as ordinary text.
        let renderer = renderer();
        let tokenizer = renderer.tokenizer();
        for token in FORMAT_TOKENS {
            let arguments = object(vec![(token, JsonValue::String(token.to_string()))]);
            let conversation = Conversation::new(vec![
                Message::text(Role::User, token),
                Message::new(Role::Assistant)
                    .with_reasoning(token)
                    .with_text(token)
                    .with_tool_call(ToolCall::new(token, arguments).unwrap()),
                Message::new(Role::Tool).with_tool_result(ToolResult::new(token)),
            ]);
            let text = token.bytes().map(TokenId::from).collect::<Vec<_>>();
            let expected = [
                tokens(tokenizer, &format!("{START}<|user|>")),
                text.clone(),
                tokens(tokenizer, "<|assistant|><think>"),
                text.clone(),
                tokens(tokenizer, "</think>"),
                text.clone(),
                tokens(tokenizer, "<tool_call>"),
                text.clone(),
                tokens(tokenizer, "<arg_key>"),
                text.clone(),
                tokens(tokenizer, "</arg_key><arg_value>"),
                text.clone(),
                tokens(tokenizer, "</arg_value></tool_call><|observation|><tool_response>"),
                text,
                tokens(tokenizer, "</tool_response>"),
            ];
            assert_eq!(renderer.render(&conversation).unwrap().tokens(), expected.concat());
        }
    }

    #[test]
    fn test_glm_renderer_render_identified_results() {
        let assistant = Message::new(Role::Assistant)
            .with_tool_call(weather_call().with_id("a"))
            .with_tool_call(weather_call().with_id("B"))
            .with_tool_call(weather_call().with_id("b"));
        let results = Message::new(Role::Tool)
            .with_tool_result(ToolResult::new("Z").with_call_id("b"))
            .with_tool_result(ToolResult::new("Y").with_call_id("B"));
        let conversation = Conversation::new(vec![
            assistant.clone(),
            results.clone(),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("X").with_call_id("a")),
        ]);
        let renderer = renderer_for(GlmTemplate::V5_4);
        let aligned = renderer.render_with_alignment(&conversation).unwrap();
        let output = aligned.output();
        let (range, turn) = output.turns().entries().last().unwrap();
        assert_eq!(turn.messages(), &[2, 1]);
        assert_eq!(
            &output.rendered().tokens()[range.clone()],
            tokens(
                renderer.tokenizer(),
                concat!(
                    "<|observation|><tool_response>X</tool_response>",
                    "<tool_response>Y</tool_response><tool_response>Z</tool_response>",
                )
            ),
        );

        // The identifiers reorder parts within a message as well as across messages.
        let regions = output.regions().entries();
        for ((range, label), (message, part)) in regions[regions.len() - 3..].iter().zip([(2, 0), (1, 1), (1, 0)]) {
            assert_eq!(*label, Region::Part { message, part });
            assert_eq!(aligned.alignment().sources(from_ref(range)).unwrap(), from_ref(&(message..message + 1)));
        }

        // A subset of the calls can have results. The older template always keeps the supplied order.
        let partial = Conversation::new(vec![assistant.clone(), results.clone()]);
        let ordered = tokens(renderer.tokenizer(), "<tool_response>Y</tool_response><tool_response>Z</tool_response>");
        assert!(renderer.render(&partial).unwrap().tokens().ends_with(&ordered));
        let original = tokens(renderer.tokenizer(), "<tool_response>Z</tool_response><tool_response>Y</tool_response>");
        assert!(renderer_for(GlmTemplate::V5_2).render(&partial).unwrap().tokens().ends_with(&original));

        // One invalid identifier prevents the entire observation from being sorted.
        for id in ["", "unknown", "B"] {
            let invalid = Message::new(Role::Tool).with_tool_result(ToolResult::new("X").with_call_id(id));
            let conversation = partial.clone().with_message(invalid);
            let mut expected = original.clone();
            expected.extend(tokens(renderer.tokenizer(), "<tool_response>X</tool_response>"));
            assert!(renderer.render(&conversation).unwrap().tokens().ends_with(&expected));
        }
        for call in [weather_call(), weather_call().with_id("B")] {
            let conversation = Conversation::new(vec![assistant.clone().with_tool_call(call), results.clone()]);
            assert!(renderer.render(&conversation).unwrap().tokens().ends_with(&original));
        }
    }

    #[test]
    fn test_glm_renderer_render_media() {
        let renderer = renderer_for(GlmTemplate::V5_4);
        let conversation = Conversation::new(vec![
            Message::new(Role::User).with_content_part(ContentPart::Image { token_count: 2 }),
            Message::new(Role::Tool).with_tool_result(ToolResult::new(vec![ContentPart::Video {
                frames: vec![
                    VideoFrame::new(Duration::from_millis(1_250), 1),
                    VideoFrame::new(Duration::from_millis(1_750), 2),
                ],
            }])),
        ]);
        let aligned = renderer.render_with_alignment(&conversation).unwrap();
        let output = aligned.output();
        let rendered = output.rendered();
        assert_eq!(&renderer.render(&conversation).unwrap(), rendered);
        let start = tokens(renderer.tokenizer(), START).len();
        assert_eq!(rendered.image_spans(), from_ref(&(start + 2..start + 4)));
        let first = start + 9;
        let second = first + 3 + "1.2 seconds".len();
        assert_eq!(rendered.video_spans(), &[first..first + 1, second..second + 2]);
        assert_eq!(rendered.supervision(), vec![false; rendered.tokens().len()]);
        assert_labels(
            renderer.tokenizer(),
            rendered,
            output.regions(),
            &[
                ("<|system|>Reasoning Effort: Max", Region::Setting),
                ("<|begin_of_image|><|image|><|image|><|end_of_image|>", Region::Part { message: 0, part: 0 }),
                (
                    concat!(
                        "<tool_response><|begin_of_video|><|begin_of_image|><|image|><|end_of_image|>1.2 seconds",
                        "<|begin_of_image|><|image|><|image|><|end_of_image|>1.8 seconds",
                        "<|end_of_video|></tool_response>",
                    ),
                    Region::Part { message: 1, part: 0 },
                ),
            ],
        );

        // Whitespace between two images is internal to the assistant message.
        let assistant = Message::new(Role::Assistant)
            .with_content_part(ContentPart::Image { token_count: 1 })
            .with_text(" A ")
            .with_content_part(ContentPart::Image { token_count: 1 });
        let image = "<|begin_of_image|><|image|><|end_of_image|>";
        let expected = format!("{START}<|assistant|><think></think>{image} A {image}<|user|>");
        let rendered = renderer.render(&Conversation::new(vec![assistant])).unwrap();
        assert_eq!(rendered.tokens(), tokens(renderer.tokenizer(), &expected));

        for (content, expected) in [
            (ContentPart::Audio { token_count: 1 }, "GLM 5.4 does not accept audio"),
            (ContentPart::ImageGrid { rows: 1, columns: 1 }, "the GLM 5.4 format has no image grids"),
            (
                ContentPart::video::<VideoTimestamp>(1, []),
                "video timestamps must be non-empty and in presentation order",
            ),
            (
                ContentPart::video(1, [2, 1].map(Duration::from_millis)),
                "video timestamps must be non-empty and in presentation order",
            ),
        ] {
            let conversation = Conversation::new(vec![Message::new(Role::User).with_content_part(content)]);
            assert!(matches!(
                renderer.render(&conversation),
                Err(RendererError::InvalidConversation { message }) if message == expected,
            ));
        }
    }

    #[test]
    fn test_glm_renderer_render_errors() {
        let renderer = renderer();
        let namespace = ToolNamespace::new("files").with_tool(Tool::new("read"));
        assert!(matches!(
            renderer.render(&Conversation::default().with_tool(namespace)),
            Err(RendererError::InvalidConversation { message })
                if message == "the GLM 5.2 format has no tool namespaces",
        ));

        let assistant = Message::new(Role::Assistant);
        let call = ToolCall::new("f", object(vec![])).unwrap();
        let infinity = object(vec![("x", JsonValue::Float(f64::INFINITY))]);
        for (message, expected) in [
            (Message::new(Role::Developer), "the GLM 5.2 format has no developer messages"),
            (Message::text(Role::Developer, "A"), "the GLM 5.2 format has no developer messages"),
            (
                Message::text(Role::User, "A").with_content_part(ContentPart::Image { token_count: 1 }),
                "the GLM 5.2 renderer accepts only text",
            ),
            (
                Message::new(Role::User).with_content_part(ContentPart::ImageGrid { rows: 2, columns: 3 }),
                "the GLM 5.2 renderer accepts only text",
            ),
            (
                assistant.clone().with_content_part(ContentPart::Audio { token_count: 1 }),
                "the GLM 5.2 renderer accepts only text",
            ),
            (
                Message::new(Role::Tool)
                    .with_tool_result(ToolResult::new(vec![ContentPart::video(1, [Duration::ZERO])])),
                "the GLM 5.2 renderer accepts only text",
            ),
            (Message::text(Role::User, "A").with_reasoning("B"), "the `user` message at index 0 cannot have reasoning"),
            (assistant.clone().with_commentary("A"), "the GLM 5.2 format has no commentary"),
            (
                assistant.clone().with_text(" ").with_reasoning("A"),
                "the GLM 5.2 format has no reasoning after another part of the same message",
            ),
            (
                assistant.clone().with_text("A").with_reasoning("").with_is_complete(false),
                "the GLM 5.2 format has no reasoning after another part of the same message",
            ),
            (
                assistant.clone().with_text("A").with_reasoning("B"),
                "the GLM 5.2 format has no reasoning after another part of the same message",
            ),
            (
                assistant.clone().with_reasoning("A").with_reasoning("B"),
                "the GLM 5.2 format has no reasoning after another part of the same message",
            ),
            (
                assistant.clone().with_tool_call(call).with_text("A"),
                "the GLM 5.2 format has no text after a tool call of the same message",
            ),
            (
                Message::new(Role::Tool).with_tool_result(ToolResult::new(JsonValue::Null)),
                "the GLM 5.2 format has no JSON tool results",
            ),
            (
                Message::new(Role::Tool).with_tool_result(ToolResult::new("A").with_is_error(true)),
                "the GLM 5.2 format has no failed tool results",
            ),
        ] {
            assert!(matches!(
                renderer.render(&Conversation::new(vec![message])),
                Err(RendererError::InvalidConversation { message }) if message == expected,
            ));
        }
        let message = assistant.with_tool_call(ToolCall::new("f", infinity).unwrap());
        assert!(matches!(
            renderer.render(&Conversation::new(vec![message])),
            Err(RendererError::Json(JsonError::Invalid { message }))
                if message == "cannot serialize the non-finite float `inf`",
        ));
    }

    #[test]
    #[ignore = "requires a GLM 5.2 tokenizer in `RYFT_GLM_5_2_RELEASE_DIRECTORY`"]
    fn test_glm_renderer_render_release_parity() {
        // Recorded with the release template, Jinja 3.1.6 and tokenizers 0.22.2, plus the final `<|user|>`.
        let renderer = release_renderer(GlmTemplate::V5_2);
        assert_eq!(
            renderer.render(&tool_conversation()).unwrap().tokens(),
            &[
                154822, 154824, 154826, 25062, 287, 29905, 371, 25, 7487, 154826, 198, 2, 13843, 271, 2610, 1231, 1618,
                825, 476, 803, 5746, 311, 7789, 448, 279, 1196, 3239, 382, 2610, 525, 3897, 448, 729, 32479, 2878, 366,
                15906, 1472, 15906, 29, 11868, 9488, 510, 27, 15906, 397, 4913, 606, 788, 330, 15194, 497, 330, 4684,
                788, 330, 28876, 1959, 7245, 3328, 2105, 10460, 330, 13777, 788, 5212, 1313, 788, 330, 1700, 497, 330,
                13185, 788, 5212, 8923, 788, 5212, 1313, 788, 330, 917, 14335, 330, 13769, 788, 5212, 1313, 788, 330,
                11656, 30849, 11243, 522, 15906, 1339, 2461, 1817, 729, 1618, 11, 2550, 279, 729, 829, 323, 5977, 2878,
                279, 2701, 11868, 3561, 510, 154843, 90, 1688, 11489, 92, 154847, 90, 858, 16159, 12, 16, 92, 154848,
                154849, 90, 858, 19048, 12, 16, 92, 154850, 154847, 90, 858, 16159, 12, 17, 92, 154848, 154849, 90,
                858, 19048, 12, 17, 92, 154850, 1112, 154844, 154826, 2823, 9809, 13, 220, 154827, 12089, 30, 220,
                154828, 154841, 7379, 432, 13, 220, 154842, 10056, 752, 1401, 13, 154843, 15194, 154847, 8923, 154848,
                154849, 59190, 154850, 154847, 13769, 154848, 154849, 17, 154850, 154844, 154843, 1678, 154844, 154829,
                154845, 54669, 220, 154846, 154845, 2753, 263, 154846, 154828, 154841, 154842, 50, 27208, 518, 36951,
                13, 154827,
            ],
        );

        // The template joins the text parts of a message, so a token can cross their boundary.
        let conversation = |parts: &[&str]| {
            let parts = parts.iter().map(|text| ContentPart::Text(text.to_string())).collect::<Vec<_>>();
            let message = |role| parts.iter().cloned().fold(Message::new(role), Message::with_content_part);
            Conversation::new(vec![
                message(Role::User),
                message(Role::Assistant),
                Message::new(Role::Tool).with_tool_result(ToolResult::new(parts.clone())),
            ])
        };
        let rendered = renderer.render(&conversation(&["Par", "is"])).unwrap();
        assert_eq!(rendered, renderer.render(&conversation(&["Paris"])).unwrap());
        assert_eq!(rendered.tokens().iter().filter(|token| **token == 59190).count(), 3);

        // Text that spells markers has the tokens of a tokenizer without these markers.
        let conversation = Conversation::new(vec![Message::text(Role::User, "a <think>b</think><tool_call>")]);
        assert_eq!(
            renderer.render(&conversation).unwrap().tokens(),
            &[
                154822, 154824, 154826, 25062, 287, 29905, 371, 25, 7487, 154827, 64, 366, 26779, 51069, 522, 26779,
                1784, 14163, 13420, 29,
            ],
        );
    }

    #[test]
    fn test_glm_renderer_render_with_alignment() {
        let renderer = renderer();
        let call = ToolCall::new("f", object(vec![("k", JsonValue::Integer(1))])).unwrap();
        let conversation = Conversation::new(vec![
            Message::text(Role::System, "a").with_content_part(ContentPart::Text("b".to_string())),
            Message::text(Role::User, "Hi"),
            Message::new(Role::Assistant).with_reasoning("Hm").with_text("C").with_tool_call(call),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("x")),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("y")),
            Message::new(Role::Assistant).with_sampled_tokens(tokens(renderer.tokenizer(), "D")),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("z")),
            Message::text(Role::Assistant, "E"),
        ])
        .with_tool(Tool::new("f"))
        .with_tool(Tool::new("hidden").with_defer_loading(true))
        .with_tool(Tool::new("g").with_defer_loading(false).with_return_schema(object(vec![])));
        let aligned = renderer.render_with_alignment(&conversation).unwrap();
        assert_eq!(aligned.output().rendered(), &renderer.render(&conversation).unwrap());

        let f = r#"{"name": "f", "description": "", "parameters": {}}"#;
        let g = r#"{"name": "g", "description": "", "parameters": {}, "response": {}}"#;
        let tools = format!("<|system|>{TOOLS_START}{f}\n{g}\n{TOOLS_END}{TOOL_CALL_EXAMPLE}");
        assert_origins(
            renderer.tokenizer(),
            &aligned,
            &[
                (&format!("{START}{tools}<|system|>"), &[]),
                ("ab", &[0]),
                ("<|user|>", &[]),
                ("Hi", &[1]),
                ("<|assistant|><think>", &[]),
                ("Hm", &[2]),
                ("</think>", &[]),
                ("C", &[2]),
                ("<tool_call>", &[]),
                ("f", &[2]),
                ("<arg_key>", &[]),
                ("k", &[2]),
                ("</arg_key><arg_value>", &[]),
                ("1", &[2]),
                ("</arg_value></tool_call><|observation|><tool_response>", &[]),
                ("x", &[3]),
                ("</tool_response><tool_response>", &[]),
                ("y", &[4]),
                ("</tool_response><|assistant|><think>", &[]),
                ("D", &[5]),
                ("</think><|observation|><tool_response>", &[]),
                ("z", &[6]),
                ("</tool_response><|assistant|><think></think>", &[]),
                ("E", &[7]),
                ("<|user|>", &[]),
            ],
        );

        // The tool messages share a turn, and the last turn includes the stop token.
        assert_labels(
            renderer.tokenizer(),
            aligned.output().rendered(),
            aligned.output().turns(),
            &[
                ("<|system|>Reasoning Effort: Max", Turn::new(0, vec![])),
                (&tools, Turn::new(1, vec![])),
                ("<|system|>ab", Turn::new(2, vec![0])),
                ("<|user|>Hi", Turn::new(3, vec![1])),
                (
                    "<|assistant|><think>Hm</think>C<tool_call>f<arg_key>k</arg_key><arg_value>1</arg_value>\
                    </tool_call>",
                    Turn::new(4, vec![2]),
                ),
                (
                    "<|observation|><tool_response>x</tool_response><tool_response>y</tool_response>",
                    Turn::new(5, vec![3, 4]),
                ),
                ("<|assistant|><think>D</think>", Turn::new(6, vec![5])),
                ("<|observation|><tool_response>z</tool_response>", Turn::new(7, vec![6])),
                ("<|assistant|><think></think>E<|user|>", Turn::new(8, vec![7])),
            ],
        );
        assert_labels(
            renderer.tokenizer(),
            aligned.output().rendered(),
            aligned.output().regions(),
            &[
                ("<|system|>Reasoning Effort: Max", Region::Setting),
                (f, Region::ToolDeclaration { tool: 0 }),
                (g, Region::ToolDeclaration { tool: 2 }),
                ("a", Region::Part { message: 0, part: 0 }),
                ("b", Region::Part { message: 0, part: 1 }),
                ("Hi", Region::Part { message: 1, part: 0 }),
                ("<think>Hm</think>", Region::Part { message: 2, part: 0 }),
                ("C", Region::Part { message: 2, part: 1 }),
                (
                    "<tool_call>f<arg_key>k</arg_key><arg_value>1</arg_value></tool_call>",
                    Region::Part { message: 2, part: 2 },
                ),
                ("<tool_response>x</tool_response>", Region::Part { message: 3, part: 0 }),
                ("<tool_response>y</tool_response>", Region::Part { message: 4, part: 0 }),
                ("<tool_response>z</tool_response>", Region::Part { message: 6, part: 0 }),
                ("E", Region::Part { message: 7, part: 0 }),
            ],
        );
    }

    #[test]
    fn test_glm_renderer_render_prompt() {
        let renderer = renderer();
        let user = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        assert_eq!(
            renderer.render_prompt(&user),
            rendered(renderer.tokenizer(), &[(START, false), ("<|user|>Hi<|assistant|><think>", false)], Vec::new()),
        );
        let without_thinking = user.clone().with_reasoning_effort(ReasoningEffort::Named("none".to_string()));
        assert_eq!(
            renderer.render_prompt(&without_thinking),
            rendered(
                renderer.tokenizer(),
                &[("[gMASK]<sop><|user|>Hi<|assistant|><think></think>", false)],
                Vec::new(),
            ),
        );

        // Like the template, a prompt can follow an assistant message.
        assert_eq!(
            renderer.render_prompt(&user.clone().with_message(Message::text(Role::Assistant, "A"))),
            rendered(
                renderer.tokenizer(),
                &[
                    (START, false),
                    ("<|user|>Hi<|assistant|><think>", false),
                    ("</think>A", true),
                    ("<|assistant|><think>", false),
                ],
                Vec::new(),
            ),
        );

        // A prompt cannot follow every end of a response.
        for (sampled, expected) in [
            ("</think>A<|endoftext|>", "a prompt cannot follow sampled tokens that end the conversation"),
            ("</think>A", "a prompt cannot follow sampled tokens that do not end with a stop token"),
        ] {
            let sampled = tokens(renderer.tokenizer(), sampled);
            let message = Message::new(Role::Assistant).with_sampled_tokens(sampled);
            assert!(matches!(
                renderer.render_prompt(&user.clone().with_message(message)),
                Err(RendererError::InvalidConversation { message }) if message == expected,
            ));
        }
    }

    #[test]
    fn test_glm_renderer_render_prompt_reasoning() {
        let conversation = Conversation::new(vec![
            Message::new(Role::Assistant).with_reasoning("Hm").with_text("A"),
            Message::text(Role::User, "B"),
        ]);
        let low = conversation.clone().with_reasoning_effort(ReasoningEffort::Named("low".to_string()));
        let disabled = conversation.with_reasoning_effort(ReasoningEffort::Named("none".to_string()));
        for template in [GlmTemplate::V5_3, GlmTemplate::V5_4] {
            let renderer = renderer_for(template);
            assert!(renderer.preserve_reasoning());
            let start = "[gMASK]<sop><|system|>Reasoning Effort: Low<|assistant|><think>";
            let end = "</think>A<|user|>B<|assistant|><think>";
            assert_eq!(
                renderer.render_prompt(&low).unwrap().tokens(),
                tokens(renderer.tokenizer(), &format!("{start}Hm{end}")),
            );
            assert!(matches!(
                renderer.render_prompt(&disabled),
                Err(RendererError::InvalidConversation { message })
                    if message == format!("the {} reasoning effort must be `low`, `high` or `max`", template.name()),
            ));

            let renderer = CheckedRenderer(renderer.0.with_preserve_reasoning(false));
            assert_eq!(
                renderer.render_prompt(&low).unwrap().tokens(),
                tokens(renderer.tokenizer(), &format!("{start}{end}")),
            );
        }
    }

    #[test]
    fn test_glm_renderer_render_prompt_incomplete_message() {
        let renderer = renderer();
        let user = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        let without_thinking = user.clone().with_reasoning_effort(ReasoningEffort::Named("none".to_string()));
        let call = ToolCall::new("f", object(vec![])).unwrap();
        let assistant = Message::new(Role::Assistant);
        for (conversation, message, expected) in [
            // Reasoning stays open if it is the last part.
            (&user, assistant.clone().with_reasoning("Hm "), "Hm "),
            (&user, assistant.clone().with_reasoning(""), ""),
            (&user, assistant.clone().with_reasoning("Hm").with_text(" The answer is "), "Hm</think>The answer is"),
            (&user, assistant.clone().with_text("A"), "</think>A"),
            (&user, assistant.clone().with_tool_call(call), "</think><tool_call>f</tool_call>"),
            // Without thinking, the prompt already ends the thought.
            (&without_thinking, assistant.clone().with_text("A"), "A"),
        ] {
            assert_continued(&renderer, renderer.tokenizer(), conversation, message, expected);
        }

        let conversation = without_thinking.with_message(assistant.with_reasoning("Hm").with_is_complete(false));
        assert!(matches!(
            renderer.render_prompt(&conversation),
            Err(RendererError::InvalidConversation { message })
                if message == "reasoning in an incomplete GLM 5.2 message requires that thinking is enabled",
        ));
    }

    #[test]
    fn test_glm_renderer_render_prompt_incomplete_sampled_tokens() {
        let renderer = renderer();
        let user = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        let response = "Hm</think>A<tool_call>f<arg_key>k</arg_key><arg_value>1</arg_value></tool_call><|observation|>";
        assert_resumed(&renderer, &user, &tokens(renderer.tokenizer(), response));
        let without_thinking = user.with_reasoning_effort(ReasoningEffort::Named("none".to_string()));
        assert_resumed(&renderer, &without_thinking, &tokens(renderer.tokenizer(), "Hello<|user|>"));
    }

    #[test]
    #[ignore = "requires a GLM 5.2 tokenizer in `RYFT_GLM_5_2_RELEASE_DIRECTORY`"]
    fn test_glm_renderer_render_prompt_release_parity() {
        let renderer = release_renderer(GlmTemplate::V5_2);
        // At revision `cf457fa734ab`, deferral removes the entire declaration but leaves the tools block in place.
        let tool = Tool::new("weather")
            .with_description("Look up the weather.")
            .with_parameters(JsonValue::parse(r#"{"type":"object"}"#).unwrap())
            .with_return_schema(
                JsonValue::parse(r#"{"type":"object","description":"Weather at the requested city."}"#).unwrap(),
            );
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        let start: &[TokenId] = &[
            154822, 154824, 154826, 25062, 287, 29905, 371, 25, 7487, 154826, 198, 2, 13843, 271, 2610, 1231, 1618,
            825, 476, 803, 5746, 311, 7789, 448, 279, 1196, 3239, 382, 2610, 525, 3897, 448, 729, 32479, 2878, 366,
            15906, 1472, 15906, 29, 11868, 9488, 510, 27, 15906, 397,
        ];
        let declaration: &[TokenId] = &[
            4913, 606, 788, 330, 15194, 497, 330, 4684, 788, 330, 10375, 705, 279, 9101, 10460, 330, 13777, 788, 5212,
            1313, 788, 330, 1700, 14335, 330, 2322, 788, 5212, 1313, 788, 330, 1700, 497, 330, 4684, 788, 330, 28876,
            518, 279, 11218, 3283, 1189, 11243,
        ];
        let end: &[TokenId] = &[
            522, 15906, 1339, 2461, 1817, 729, 1618, 11, 2550, 279, 729, 829, 323, 5977, 2878, 279, 2701, 11868, 3561,
            510, 154843, 90, 1688, 11489, 92, 154847, 90, 858, 16159, 12, 16, 92, 154848, 154849, 90, 858, 19048, 12,
            16, 92, 154850, 154847, 90, 858, 16159, 12, 17, 92, 154848, 154849, 90, 858, 19048, 12, 17, 92, 154850,
            1112, 154844, 154827, 13041, 154828, 154841,
        ];
        let prompt = renderer.render_prompt(&conversation.clone().with_tool(tool.clone())).unwrap();
        assert_eq!(prompt.tokens(), [start, declaration, end].concat());
        let prompt = renderer.render_prompt(&conversation.with_tool(tool.with_defer_loading(true))).unwrap();
        assert_eq!(prompt.tokens(), [start, end].concat());

        let conversation = Conversation::new(vec![Message::text(Role::User, " Paris? ")]);
        let prompt = renderer.render_prompt(&conversation).unwrap();
        assert_eq!(
            prompt.tokens(),
            &[154822, 154824, 154826, 25062, 287, 29905, 371, 25, 7487, 154827, 12089, 30, 220, 154828, 154841],
        );

        // The parser recognizes the markers that the release does not flag as special.
        let sampled = tokens(
            renderer.tokenizer(),
            "Hm</think>Yes<tool_call>weather<arg_key>city</arg_key><arg_value>Paris</arg_value><arg_key>days</arg_key>\
            <arg_value>2</arg_value></tool_call><|observation|>",
        );
        let response = renderer.parse(&sampled).unwrap();
        let expected = Message::new(Role::Assistant).with_reasoning("Hm").with_text("Yes");
        assert_eq!(response, expected.with_tool_call(weather_call()));

        // The next prompt keeps the sampled tokens after the first prompt.
        let conversation = conversation
            .with_message(response.with_sampled_tokens(sampled.clone()))
            .with_message(Message::new(Role::Tool).with_tool_result(ToolResult::new("Sunny")));
        let next_prompt = renderer.render_prompt(&conversation).unwrap();
        assert_sampled_response(&next_prompt, &prompt, &sampled, 0);

        // The tool declarations in the prompt determine the types of the arguments.
        let prompt = renderer.render_prompt(&conversation.with_tool(weather_tool())).unwrap();
        let response = "</think><tool_call>weather<arg_key>city</arg_key><arg_value>3</arg_value></tool_call>";
        let response = tokens(renderer.tokenizer(), response);
        let (message, _) = renderer.response_parser(&prompt).unwrap().parse(&response).unwrap();
        let call = ToolCall::new("weather", object(vec![("city", JsonValue::String("3".to_string()))])).unwrap();
        assert_eq!(message, Message::new(Role::Assistant).with_tool_call(call));
    }

    #[test]
    #[ignore = "requires a GLM 5.3 tokenizer in `RYFT_GLM_5_3_RELEASE_DIRECTORY`"]
    fn test_glm_renderer_render_prompt_glm_5_3_release_parity() {
        let renderer = release_renderer(GlmTemplate::V5_3);
        assert_reasoning_and_tool_order(&renderer);
    }

    #[test]
    #[ignore = "requires a GLM 5.4 tokenizer in `RYFT_GLM_5_4_RELEASE_DIRECTORY`"]
    fn test_glm_renderer_render_prompt_glm_5_4_release_parity() {
        let renderer = release_renderer(GlmTemplate::V5_4);
        assert_reasoning_and_tool_order(&renderer);

        // Glm5NextProcessor in Transformers 5.27.1 prints frame 1,500 as 50.1 seconds. Rounding the presentation
        // time to nanoseconds before formatting would produce 50.0 seconds.
        let frame_rate = 30_000.0 / 1_001.0;
        let timestamps = [0, 112, 1_500].map(|index| VideoTimestamp::from_secs_f64(index as f64 / frame_rate).unwrap());
        let user = Message::new(Role::User)
            .with_content_part(ContentPart::Image { token_count: 2 })
            .with_text("Q")
            .with_content_part(ContentPart::video(2, timestamps));
        let prompt = renderer.render_prompt(&Conversation::new(vec![user])).unwrap();
        assert_eq!(
            prompt.tokens(),
            &[
                154822, 154824, 154826, 25062, 287, 29905, 371, 25, 7487, 154827, 154830, 154854, 154854, 154831, 48,
                154832, 154830, 154854, 154854, 154831, 15, 13, 15, 6486, 154830, 154854, 154854, 154831, 18, 13, 22,
                6486, 154830, 154854, 154854, 154831, 99200, 13, 16, 6486, 154833, 154828, 154841,
            ],
        );
        assert_eq!(prompt.image_spans(), from_ref(&(11..13)));
        assert_eq!(prompt.video_spans(), &[17..19, 25..27, 33..35]);

        let literal = Conversation::new(vec![Message::text(Role::User, "<|image|><|video|>")]);
        let prompt = renderer.render_prompt(&literal).unwrap();
        assert!(!prompt.tokens().iter().any(|token| matches!(token, 154854 | 154855)));
    }

    #[test]
    fn test_glm_renderer_render_prompt_with_alignment() {
        let renderer = renderer();
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        let aligned = renderer.render_prompt_with_alignment(&conversation).unwrap();
        assert_origins(
            renderer.tokenizer(),
            &aligned,
            &[(&format!("{START}<|user|>"), &[]), ("Hi", &[0]), ("<|assistant|><think>", &[])],
        );
        assert_labels(
            renderer.tokenizer(),
            aligned.output().rendered(),
            aligned.output().turns(),
            &[
                ("<|system|>Reasoning Effort: Max", Turn::new(0, vec![])),
                ("<|user|>Hi", Turn::new(1, vec![0])),
                ("<|assistant|><think>", Turn::new(2, vec![])),
            ],
        );
        assert_labels(
            renderer.tokenizer(),
            aligned.output().rendered(),
            aligned.output().regions(),
            &[
                ("<|system|>Reasoning Effort: Max", Region::Setting),
                ("Hi", Region::Part { message: 0, part: 0 }),
                ("<|assistant|><think>", Region::GenerationPrefix),
            ],
        );
    }

    #[test]
    fn test_glm_renderer_stop_tokens() {
        assert_eq!(renderer().stop_tokens(), &[256, 260, 262]);
    }

    #[test]
    fn test_glm_renderer_parse() {
        let renderer = renderer();
        let parse = |text: &str| renderer.parse(&tokens(renderer.tokenizer(), text));

        // Rendering and then parsing an assistant message round trips.
        let arguments = object(vec![
            ("city", JsonValue::String("New York".to_string())),
            ("nested", object(vec![("b", JsonValue::Array(vec![JsonValue::Float(1.0)])), ("a", JsonValue::Null)])),
        ]);
        let message = Message::new(Role::Assistant)
            .with_reasoning(" Let me check.\n")
            .with_text("Checking.")
            .with_tool_call(ToolCall::new("f", arguments).unwrap())
            .with_tool_call(ToolCall::new("g", object(vec![])).unwrap());
        let rendered = renderer.render(&Conversation::new(vec![message.clone()])).unwrap();
        assert_eq!(renderer.parse(&supervised_tokens(&rendered)), Ok(message));

        // Without the prompt, only the end of the thought shows that the response starts with reasoning.
        assert_eq!(parse("Hm</think>A<|user|>"), Ok(Message::new(Role::Assistant).with_reasoning("Hm").with_text("A")));
        assert_eq!(parse("</think>A<|endoftext|>"), Ok(Message::text(Role::Assistant, "A")));
        assert_eq!(parse("Hm<|user|>"), Ok(Message::text(Role::Assistant, "Hm")));
        assert_eq!(parse(""), Ok(Message::new(Role::Assistant)));

        // An argument is a string unless it is valid JSON.
        for (text, expected) in [
            ("3", JsonValue::Integer(3)),
            ("\"3\"", JsonValue::String("3".to_string())),
            ("3 days", JsonValue::String("3 days".to_string())),
            ("NaN", JsonValue::String("NaN".to_string())),
            ("", JsonValue::String(String::new())),
            ("{\"a\": [", JsonValue::String("{\"a\": [".to_string())),
        ] {
            let response = format!("<tool_call>f<arg_key>k</arg_key><arg_value>{text}</arg_value></tool_call>");
            let call = ToolCall::new("f", object(vec![("k", expected)])).unwrap();
            assert_eq!(parse(&response), Ok(Message::new(Role::Assistant).with_tool_call(call)));
        }
    }

    #[test]
    fn test_glm_renderer_parse_errors() {
        let renderer = renderer();
        for (response, expected) in [
            ("A<|user|>B", "unexpected token at position 2 after the stop token"),
            ("A<think>", "unexpected control token at position 1"),
            ("<tool_call>f", "the tool call at position 0 ends without `</tool_call>`"),
            ("A<tool_call>f<arg_key>k<|user|>", "the tool call at position 1 ends without `</tool_call>`"),
            ("<tool_call>f<arg_value>", "unexpected control token at position 2"),
            ("<tool_call>f<arg_key>k</arg_key></tool_call>", "unexpected control token at position 5"),
            ("<tool_call>f<arg_key>k</arg_key>\n<arg_value>", "expected `<arg_value>` at position 5"),
            (
                "<tool_call>f<arg_key>k</arg_key><arg_value>1</arg_value>\n</tool_call>",
                "expected `<arg_key>` at position 8",
            ),
            (
                "<tool_call>f<arg_key>k</arg_key><arg_value>1</arg_value><arg_key>k</arg_key><arg_value>2</arg_value>\
                </tool_call>",
                "the tool call at position 0 has a repeated key",
            ),
        ] {
            assert!(matches!(
                renderer.parse(&tokens(renderer.tokenizer(), response)),
                Err(RendererError::MalformedResponse { message }) if message == expected,
            ));
        }
        assert!(matches!(
            renderer.parse(&[999]),
            Err(RendererError::Tokenizer(TokenizerError::Decoding { message }))
                if message == "unknown token identifier 999",
        ));
    }

    #[test]
    fn test_glm_renderer_parse_with_regions() {
        let renderer = renderer();
        let call = ToolCall::new("f", object(vec![("x", JsonValue::Integer(1))])).unwrap();
        let message = Message::new(Role::Assistant).with_text("Hi").with_tool_call(call.clone());
        assert_parsed_regions(&renderer, &message);
        assert_parsed_regions(&renderer, &message.with_tool_call(call));
        let message = Message::new(Role::Assistant).with_reasoning("Hm.").with_text("Hi");
        assert_parsed_regions(&renderer, &message);

        // The model can write text after a call. An empty thought and the stop token have no region.
        assert_response_regions(
            &renderer,
            renderer.tokenizer(),
            "</think><tool_call>f</tool_call>A<|user|>",
            &[
                ("<tool_call>f</tool_call>", Region::Part { message: 0, part: 0 }),
                ("A", Region::Part { message: 0, part: 1 }),
            ],
        );
    }

    #[test]
    fn test_glm_renderer_response_parser() {
        let renderer = renderer();
        let user = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        let without_thinking = user.clone().with_reasoning_effort(ReasoningEffort::Named("none".to_string()));
        let parse = |conversation: &Conversation, response: &str| {
            let prompt = renderer.render_prompt(conversation).unwrap();
            let response = tokens(renderer.tokenizer(), response);
            renderer.response_parser(&prompt).unwrap().parse(&response).map(|(message, _)| message)
        };

        // The prompt determines whether the response starts with reasoning.
        assert_eq!(parse(&without_thinking, "Hm<|user|>"), Ok(Message::text(Role::Assistant, "Hm")));
        assert_eq!(parse(&user, "Hm</think><|user|>"), Ok(Message::new(Role::Assistant).with_reasoning("Hm")));
        assert!(matches!(
            parse(&user, "Hm<|user|>"),
            Err(RendererError::MalformedResponse { message })
                if message == "the reasoning at position 0 ends without `</think>`",
        ));
    }

    #[test]
    fn test_glm_renderer_response_parser_tools() {
        let renderer = renderer();
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]).with_tool(Tool::new("f"));
        let response = "</think><tool_call>weather<arg_key>city</arg_key><arg_value>3</arg_value>\
            <arg_key>days</arg_key><arg_value>3</arg_value><arg_key>q</arg_key><arg_value>3</arg_value></tool_call>\
            <tool_call>f<arg_key>city</arg_key><arg_value>3</arg_value></tool_call><|observation|>";
        let response = tokens(renderer.tokenizer(), response);
        let message = |city: JsonValue| {
            let three = JsonValue::Integer(3);
            let arguments = object(vec![("city", city), ("days", three.clone()), ("q", three.clone())]);
            Message::new(Role::Assistant)
                .with_tool_call(ToolCall::new("weather", arguments).unwrap())
                .with_tool_call(ToolCall::new("f", object(vec![("city", three)])).unwrap())
        };

        // Only the parameters of the called tool show that the city is a string. Its return type can differ.
        let schema = JsonValue::parse(r#"{"type":"object","properties":{"city":{"type":"integer"}}}"#).unwrap();
        let weather = weather_tool().with_return_schema(schema);
        for (effort, response) in [("max", response.as_slice()), ("none", &response[1..])] {
            let effort = ReasoningEffort::Named(effort.to_string());
            let conversation = conversation.clone().with_reasoning_effort(effort);
            let prompt = renderer.render_prompt(&conversation).unwrap();
            let (parsed, _) = renderer.response_parser(&prompt).unwrap().parse(response).unwrap();
            assert_eq!(parsed, message(JsonValue::Integer(3)));
            let prompt = renderer.render_prompt(&conversation.with_tool(weather.clone())).unwrap();
            let (parsed, _) = renderer.response_parser(&prompt).unwrap().parse(response).unwrap();
            assert_eq!(parsed, message(JsonValue::String("3".to_string())));
        }

        // The surrounding declaration adds one level to a return schema at the JSON nesting limit.
        let nested = format!("{}{}", "[".repeat(127), "]".repeat(127));
        let schema = JsonValue::parse(&format!(r#"{{"type":"array","examples":{nested}}}"#)).unwrap();
        let prompt = renderer.render_prompt(&conversation.with_tool(weather.with_return_schema(schema))).unwrap();
        let (parsed, _) = renderer.response_parser(&prompt).unwrap().parse(&response).unwrap();
        assert_eq!(parsed, message(JsonValue::String("3".to_string())));

        // Neither an earlier call nor text with the same words declares a tool.
        let declaration = format!("{TOOLS_START}{}\n{TOOLS_END}", format_tool(&weather_tool()).unwrap());
        let conversation = Conversation::new(vec![
            Message::text(Role::System, "A"),
            Message::text(Role::User, declaration),
            Message::new(Role::Assistant).with_tool_call(weather_call()),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("B")),
        ]);
        let prompt = renderer.render_prompt(&conversation).unwrap();
        let (parsed, _) = renderer.response_parser(&prompt).unwrap().parse(&response).unwrap();
        assert_eq!(parsed, message(JsonValue::Integer(3)));
    }

    #[test]
    fn test_glm_response_format() {
        let arguments = "<arg_key>é</arg_key><arg_value>q {\"</arg_value>\
            <arg_key>q</arg_key><arg_value>[1, {\"q\": true}]</arg_value>";
        let values = object(vec![
            ("é", JsonValue::String("q {\"".to_string())),
            ("q", JsonValue::parse(r#"[1, {"q": true}]"#).unwrap()),
        ]);
        let call = ToolCall::new("q", values).unwrap();
        let message = Message::new(Role::Assistant)
            .with_text("q\n")
            .with_tool_call(call.clone())
            .with_tool_call(call.clone())
            .with_text("é");
        let call_deltas = [
            ToolCallDelta::Name("q".to_string()),
            ToolCallDelta::Argument("é".to_string()),
            ToolCallDelta::Value(ValueDelta::Literal("q {\"".to_string())),
            ToolCallDelta::Argument("q".to_string()),
            ToolCallDelta::Value(ValueDelta::Literal(r#"[1, {"q": true}]"#.to_string())),
        ];
        let rest = format!("q\n<tool_call>q{arguments}</tool_call><tool_call>q{arguments}</tool_call>é<|user|>");

        let format = GlmResponseFormat::default();
        assert_streamed(&TestTokenizer::new(&FORMAT_TOKENS), format, &rest, &message, &call_deltas);
        let message = Message::new(Role::Assistant).with_reasoning("\nq é").with_text("q").with_tool_call(call);
        let response = format!("\nq é</think>q<tool_call>q{arguments}</tool_call><|observation|>");
        let format = GlmResponseFormat::new(GlmTemplate::V5_2, true);
        assert_streamed(&TestTokenizer::new(&FORMAT_TOKENS), format, &response, &message, &call_deltas);

        // In text, reasoning, content and values can mention the markers that cannot end them.
        let response = "<tool_call></think></think><tool_call>q<arg_key>q</arg_key>\
            <arg_value><|user|></tool_call></arg_value></tool_call>";
        let arguments = object(vec![("q", JsonValue::String("<|user|></tool_call>".to_string()))]);
        let expected = Message::new(Role::Assistant)
            .with_reasoning("<tool_call>")
            .with_text("</think>")
            .with_tool_call(ToolCall::new("q", arguments).unwrap());
        let parser = ResponseTextParser::new(GlmResponseFormat::new(GlmTemplate::V5_2, true));
        assert_eq!(final_message(&parser.finish(response).unwrap()).with_is_complete(true), expected);

        // The name of a function and the keys cannot mention any marker.
        for (response, expected) in [
            ("<tool_call>q<|user|>", "the tool call at position 0 ends without `</tool_call>`"),
            ("<tool_call>q<arg_key>q<|user|>", "the tool call at position 0 ends without `</tool_call>`"),
            ("<tool_call>q<tool_call>", "unexpected control token at position 12"),
        ] {
            let parser = ResponseTextParser::new(GlmResponseFormat::default());
            assert!(matches!(
                parser.finish(response),
                Err(RendererError::MalformedResponse { message }) if message == expected,
            ));
        }
    }

    #[test]
    fn test_glm_response_format_with_tools() {
        let string = |text: &str| JsonValue::String(text.to_string());
        for (schema, text, expected) in [
            // A string schema keeps the text, even if it is valid JSON.
            (r#"{"type":"string"}"#, "3", string("3")),
            (r#"{"type":"string"}"#, "null", string("null")),
            (r#"{"type":"string"}"#, "\"3\"", string("\"3\"")),
            // Other types can also appear next to a string.
            (r#"{"type":["string","null"]}"#, "3", string("3")),
            (r#"{"type":["string","null"]}"#, "null", JsonValue::Null),
            (r#"{"anyOf":[{"type":"string"},{"type":"null"}]}"#, "true", string("true")),
            (r#"{"anyOf":[{"type":"string"},{"type":"null"}]}"#, "null", JsonValue::Null),
            (r#"{"type":["string","boolean"]}"#, "true", JsonValue::Boolean(true)),
            (r#"{"type":["string","integer"]}"#, "3", JsonValue::Integer(3)),
            (r#"{"type":["string","integer"]}"#, "3.0", string("3.0")),
            (r#"{"type":["string","number"]}"#, "3", JsonValue::Integer(3)),
            (r#"{"type":["string","number"]}"#, "3.0", JsonValue::Float(3.0)),
            (r#"{"type":["string","array"]}"#, "[3]", JsonValue::Array(vec![JsonValue::Integer(3)])),
            (r#"{"type":["string","array"]}"#, "{}", string("{}")),
            (r#"{"type":["string","object"]}"#, "{}", object(vec![])),
            // Without a string in the schema, every valid JSON value is accepted.
            (r#"{"type":"integer"}"#, "true", JsonValue::Boolean(true)),
            (r#"{"type":"integer"}"#, "many", string("many")),
            ("{}", "3", JsonValue::Integer(3)),
            (r#"{"oneOf":[{"type":"string"}]}"#, "3", JsonValue::Integer(3)),
        ] {
            let parameters = JsonValue::parse(&format!(r#"{{"properties":{{"k":{schema}}}}}"#)).unwrap();
            let format = GlmResponseFormat::default().with_tools(vec![Tool::new("f").with_parameters(parameters)]);
            let response = format!("<tool_call>f<arg_key>k</arg_key><arg_value>{text}</arg_value></tool_call>");
            let call = ToolCall::new("f", object(vec![("k", expected)])).unwrap();
            assert_eq!(
                final_message(&ResponseTextParser::new(format).finish(&response).unwrap()).with_is_complete(true),
                Message::new(Role::Assistant).with_tool_call(call),
            );
        }
    }

    #[test]
    fn test_glm_response_format_process() {
        let mut parser = ResponseTextParser::new(GlmResponseFormat::default());
        assert_eq!(
            parser.process("I will check.").unwrap(),
            [ResponseDelta::PartStart(ResponsePartKind::Text), ResponseDelta::Text("I will check.".to_string())],
        );
        assert_eq!(
            parser.process("<tool_call>get_weather").unwrap(),
            [ResponseDelta::PartEnd, ResponseDelta::PartStart(ResponsePartKind::ToolCall)],
        );
        assert_eq!(
            parser.process("<arg_key>city</arg_key>").unwrap(),
            [
                ResponseDelta::ToolCall(ToolCallDelta::Name("get_weather".to_string())),
                ResponseDelta::ToolCall(ToolCallDelta::Argument("city".to_string())),
            ],
        );
        assert!(parser.process("<arg_value>Lon").unwrap().is_empty());
        assert_eq!(
            parser.process("don</arg_value>").unwrap(),
            [ResponseDelta::ToolCall(ToolCallDelta::Value(ValueDelta::Literal("London".to_string())))],
        );
        assert_eq!(parser.process("</tool_call>").unwrap(), [ResponseDelta::PartEnd]);
        assert_eq!(parser.finish("<|observation|>").unwrap(), [ResponseDelta::End(ResponseEnd::Stop)]);
    }

    #[test]
    fn test_glm_response_format_finish_partial_name() {
        let mut parser = ResponseTextParser::new(GlmResponseFormat::default());
        parser.process("<tool_call>get_wea").unwrap();
        assert_eq!(
            parser.finish("<arg_ke").unwrap(),
            [ResponseDelta::End(ResponseEnd::Interrupted { tool_name: Some("get_wea".to_string()) })],
        );

        let parser = ResponseTextParser::new(GlmResponseFormat::default());
        assert!(matches!(parser.finish("<tool_call>get_wea<|user|>"), Err(RendererError::MalformedResponse { .. })));
    }

    #[test]
    fn test_glm_tool_call_new() {
        let mut parser = ResponseTextParser::new(GlmToolCall::new());
        assert_eq!(
            parser.process("f(x)<arg_key>k</arg_key> between <arg_value>123</arg_value>").unwrap(),
            [
                ResponseDelta::PartStart(ResponsePartKind::ToolCall),
                ResponseDelta::ToolCall(ToolCallDelta::Name("f(x)".to_string())),
                ResponseDelta::ToolCall(ToolCallDelta::Argument("k".to_string())),
                ResponseDelta::ToolCall(ToolCallDelta::Value(ValueDelta::Literal("123".to_string()))),
            ],
        );
        assert_eq!(
            parser.process(" ignored <arg_key>k</arg_key><arg_value></arg_value></tool_call>").unwrap(),
            [
                ResponseDelta::ToolCall(ToolCallDelta::Argument("k".to_string())),
                ResponseDelta::ToolCall(ToolCallDelta::Value(ValueDelta::Literal(String::new()))),
                ResponseDelta::PartEnd,
            ],
        );
    }

    #[test]
    fn test_glm_tool_call_is_complete() {
        let mut call = GlmToolCall::new();
        let mut writer = ResponseWriter::default();
        call.process(ResponsePiece::Text("f"), 0..1, &mut writer).unwrap();
        assert!(!call.is_complete());
        call.process(ResponsePiece::Marker("</tool_call>"), 1..13, &mut writer).unwrap();
        assert!(call.is_complete());
    }

    #[test]
    fn test_glm_tool_call_finish() {
        let parser = ResponseTextParser::new(GlmToolCall::new());
        assert_eq!(
            parser.finish("get_wea<arg_ke").unwrap(),
            [
                ResponseDelta::PartStart(ResponsePartKind::ToolCall),
                ResponseDelta::End(ResponseEnd::Interrupted { tool_name: Some("get_wea".to_string()) }),
            ],
        );
    }
}
