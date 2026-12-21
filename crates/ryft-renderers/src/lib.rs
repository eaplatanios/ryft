#![doc(
    html_logo_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-renderers.svg",
    html_favicon_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-renderers.svg"
)]

//! A [`Renderer`] turns a structured conversation into the tokens that a chat model expects and parses the tokens that
//! the model samples into an assistant message.
//!
//! A [`Conversation`] holds [`Message`]s, the [`Tool`]s that the model may call and an optional [`ReasoningEffort`].
//! Each message has a [`Role`] and may carry [`ContentPart`]s (i.e., text or media placeholders), reasoning and
//! [`ToolCall`]s. Tool arguments and parameter schemas are [`JsonValue`]s, which retain the key order and number types
//! that determine how the template spells JSON.
//!
//! Choose a [`Gemma4Renderer`], [`Inkling2Renderer`], [`Mistral5Renderer`] or [`MuseGlimmer1_5Renderer`] for the model
//! and supply its [`Tokenizer`]. [`Renderer::render`] produces a [`RenderedConversation`] with the tokens, a
//! supervision mask marking which tokens the model learns to predict, and ranges of placeholders to replace with media
//! features.
//!
//! Use [`Renderer::render_prompt`] to start a new response. The remaining context is
//! [`Renderer::maximum_sequence_length`] minus the prompt length. Sample until one of the [`Renderer::stop_tokens`] or
//! the token limit, then call [`Renderer::parse`] to interpret the response. Parsing can lose information such as the
//! spelling of tool arguments and the names of authors. Keep the [sampled tokens](#sampled-tokens) for replay.
//!
//! # Sampled Tokens
//!
//! A format has one spelling for each message and a tokenizer has one encoding for each text, but a model may sample
//! another spelling (e.g., other whitespace in the arguments of a tool call) or another encoding of the same text.
//! Rendering the parsed message of a response can therefore produce tokens other than the sampled ones. The next prompt
//! would then differ from the context that the model sampled its response in, and a training example would supervise
//! tokens that the model did not sample. Reinforcement learning needs the sampled tokens themselves, since the rewards
//! and log probabilities of a rollout belong to them.
//!
//! Append an assistant message with [`Message::with_sampled_tokens`] after sampling from [`Renderer::render_prompt`].
//! Every renderer supervises those exact tokens and records their range in [`RenderedConversation::sampled_spans`]. If
//! sampling reached a stop token, the next rendering starts with the original prompt followed by the response, even
//! when more messages follow.
//!
//! This guarantee applies to valid conversations that fit in the context. Keep the renderer, tools and reasoning effort
//! fixed, retain all sampled responses and give each tool result a non-empty [name](Message::with_name). Gemma 4 can
//! drop authored reasoning when a later user message arrives. Inkling 2 and Muse Glimmer 1.5 look up unnamed results by
//! [identifier](Message::with_tool_call_id) throughout the conversation, so reusing an identifier can change the name
//! of an earlier result.
//!
//! If sampling stops early, the renderer still preserves every sampled token. When another message follows, the
//! renderer supplies the missing terminators as context. Neither a prompt nor another sampled response can follow
//! unfinished tokens directly. Muse Glimmer 1.5 permits both after `<|eom|>` because the model continues its turn after
//! that marker. No message can follow sampled tokens that end the conversation.
//!
//! In this Mistral 5 example the tokenizer has a token for `hi`, but the model samples `h` and `i` separately. The next
//! prompt retains those two tokens only when the assistant message carries its sampled tokens.
//!
//! ```rust
//! use ryft_renderers::{ContentPart, Conversation, Message, Mistral5Renderer, Renderer, Role};
//! use ryft_tokenizers::{HuggingFaceTokenizer, SpecialTokenDecoding, Tokenizer};
//!
//! const DEFINITION: &str = r#"{
//!     "added_tokens": [
//!         {"id": 19, "content": "<s>", "special": true},
//!         {"id": 20, "content": "</s>", "special": true},
//!         {"id": 21, "content": "[INST]", "special": true},
//!         {"id": 22, "content": "[/INST]", "special": true},
//!         {"id": 23, "content": "[AVAILABLE_TOOLS]", "special": true},
//!         {"id": 24, "content": "[/AVAILABLE_TOOLS]", "special": true},
//!         {"id": 25, "content": "[TOOL_RESULTS]", "special": true},
//!         {"id": 26, "content": "[/TOOL_RESULTS]", "special": true},
//!         {"id": 27, "content": "[TOOL_CALLS]", "special": true},
//!         {"id": 28, "content": "[ARGS]", "special": true},
//!         {"id": 29, "content": "[SYSTEM_PROMPT]", "special": true},
//!         {"id": 30, "content": "[/SYSTEM_PROMPT]", "special": true},
//!         {"id": 31, "content": "[THINK]", "special": true},
//!         {"id": 32, "content": "[/THINK]", "special": true},
//!         {"id": 33, "content": "[MODEL_SETTINGS]", "special": true},
//!         {"id": 34, "content": "[/MODEL_SETTINGS]", "special": true}
//!     ],
//!     "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
//!     "decoder": {"type": "ByteLevel"},
//!     "model": {
//!         "type": "BPE",
//!         "vocab": {
//!             "{": 0, "\"": 1, "}": 2, ":": 3, "_": 4, "Ġ": 5, "H": 6, "a": 7, "e": 8, "f": 9, "g": 10, "h": 11,
//!             "i": 12, "n": 13, "o": 14, "r": 15, "s": 16, "t": 17, "hi": 18
//!         },
//!         "merges": [["h", "i"]]
//!     }
//! }"#;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let renderer = Mistral5Renderer::new(HuggingFaceTokenizer::from_json(DEFINITION)?)?;
//! let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
//! let prompt = renderer.render_prompt(&conversation)?;
//! assert_eq!(
//!     renderer.tokenizer().decode(prompt.tokens(), SpecialTokenDecoding::Keep)?,
//!     r#"<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Hi[/INST]"#,
//! );
//!
//! // A model samples `h`, `i`, ` `, `t`, `h`, `e`, `r`, `e` and `</s>` from the prompt.
//! let sampled = vec![11, 12, 5, 17, 11, 8, 15, 8, 20];
//! let response = renderer.parse(&sampled)?;
//! assert_eq!(response.content(), &[ContentPart::Text("hi there".to_string())]);
//!
//! // The next prompt starts with the first prompt and the sampled tokens.
//! let next_conversation = conversation
//!     .clone()
//!     .with_message(response.clone().with_sampled_tokens(sampled.clone()))
//!     .with_message(Message::text(Role::User, "Hi again"));
//! let next_prompt = renderer.render_prompt(&next_conversation)?;
//! let sampled_span = prompt.tokens().len()..prompt.tokens().len() + sampled.len();
//! assert_eq!(&next_prompt.tokens()[..sampled_span.start], prompt.tokens());
//! assert_eq!(&next_prompt.tokens()[sampled_span.clone()], sampled);
//! assert_eq!(next_prompt.sampled_spans(), &[sampled_span.clone()]);
//!
//! // Without the sampled tokens, the renderer encodes `hi there` again, which merges `h` and `i`.
//! let rendered = renderer.render(&conversation.with_message(response))?;
//! assert_eq!(&rendered.tokens()[sampled_span.start..], &[18, 5, 17, 11, 8, 15, 8, 20]);
//! # Ok(())
//! # }
//! ```
//!
//! # Release Parity Tests
//!
//! The default tests use small synthetic tokenizers. For the release tests, set `RYFT_GEMMA_4_RELEASE_DIRECTORY`,
//! `RYFT_INKLING_2_RELEASE_DIRECTORY` and `RYFT_MUSE_GLIMMER_1_5_RELEASE_DIRECTORY` to the directories containing
//! `tokenizer.json` for Gemma 4 31B-IT, Inkling 2 Mini and Muse Glimmer 1.5 30B, respectively. Run the release tests
//! with `cargo test -p ryft-renderers --lib -- --ignored`.

pub mod gemma_4;
pub mod inkling_2;
pub mod json;
pub mod mistral_5;
pub mod muse_glimmer_1_5;

pub use gemma_4::{Gemma4Renderer, Gemma4Template};
pub use inkling_2::Inkling2Renderer;
pub use json::{JsonError, JsonFormat, JsonValue};
pub use mistral_5::Mistral5Renderer;
pub use muse_glimmer_1_5::MuseGlimmer1_5Renderer;

use std::fmt::{Display, Formatter, Result as FormatResult};
use std::ops::Range;
use std::rc::Rc;
use std::sync::Arc;

use ryft_tokenizers::{SpecialTokenEncoding, TokenId, Tokenizer, TokenizerError};
use thiserror::Error;

// TODO(eaplatanios): Review this module.

/// Error produced when constructing a renderer, rendering a conversation, or parsing sampled tokens.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Error)]
pub enum RendererError {
    #[error(transparent)]
    Tokenizer(#[from] TokenizerError),

    #[error("the tokenizer has no `{token}` token")]
    MissingSpecialToken { token: String },

    #[error("invalid conversation: {message}")]
    InvalidConversation { message: String },

    #[error("invalid rendered conversation: {message}")]
    InvalidRenderedConversation { message: String },

    #[error(transparent)]
    Json(#[from] JsonError),

    #[error("malformed response: {message}")]
    MalformedResponse { message: String },
}

/// Converts a [`Conversation`] into the tokens of one model format and parses the responses that the model samples.
/// Implementations must preserve [sampled tokens](crate#sampled-tokens) and their supervision.
pub trait Renderer {
    /// Returns the number of tokens that fit in the context, including media placeholders and the generation prefix.
    fn maximum_sequence_length(&self) -> usize;

    /// Renders `conversation` as complete turns with supervision and media placeholder spans. The renderer uses each
    /// assistant message's [sampled tokens](Message::with_sampled_tokens) verbatim if present.
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::InvalidConversation`] for unsupported inputs, invalid sampled tokens or a conversation
    /// that exceeds [`Self::maximum_sequence_length`]. Encoding text or serializing tool data can return
    /// [`RendererError::Tokenizer`] or [`RendererError::Json`], respectively.
    fn render(&self, conversation: &Conversation) -> Result<RenderedConversation, RendererError>;

    /// Renders the context for a new assistant response, including the model's generation prefix, if any. The prefix
    /// itself is never supervised.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::render`] or [`RendererError::InvalidConversation`] when the format cannot start a
    /// response here (e.g., after a conversation terminator or inside an unfinished response).
    fn render_prompt(&self, conversation: &Conversation) -> Result<RenderedConversation, RendererError>;

    /// Returns the token identifiers at which sampling of an assistant turn stops.
    fn stop_tokens(&self) -> &[TokenId];

    /// Parses one sampled assistant turn with or without its trailing stop token. The returned message contains only
    /// the parsed fields. Keep the original [sampled tokens](Message::with_sampled_tokens) for replay, even if parsing
    /// fails. When a Gemma prompt opens a thought channel, use [`Gemma4Renderer::parse_response`] with that prompt.
    ///
    /// Parsing treats one text block as a scalar string unless an empty block accompanies reasoning or tool calls.
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::MalformedResponse`] for malformed output or tokens after a stop token, and
    /// [`RendererError::Tokenizer`] if decoding fails.
    fn parse(&self, tokens: &[TokenId]) -> Result<Message, RendererError>;
}

/// Forwards the operations of a [`Renderer`] through a pointer to it.
macro_rules! impl_renderer_for_pointer {
    // The pointer must dereference to the renderer `R`.
    ($pointer:ty) => {
        impl<R: Renderer + ?Sized> Renderer for $pointer {
            #[inline]
            fn maximum_sequence_length(&self) -> usize {
                (**self).maximum_sequence_length()
            }

            #[inline]
            fn render(&self, conversation: &Conversation) -> Result<RenderedConversation, RendererError> {
                (**self).render(conversation)
            }

            #[inline]
            fn render_prompt(&self, conversation: &Conversation) -> Result<RenderedConversation, RendererError> {
                (**self).render_prompt(conversation)
            }

            #[inline]
            fn stop_tokens(&self) -> &[TokenId] {
                (**self).stop_tokens()
            }

            #[inline]
            fn parse(&self, tokens: &[TokenId]) -> Result<Message, RendererError> {
                (**self).parse(tokens)
            }
        }
    };
}

impl_renderer_for_pointer!(&R);
impl_renderer_for_pointer!(Box<R>);
impl_renderer_for_pointer!(Rc<R>);
impl_renderer_for_pointer!(Arc<R>);

/// Author of a [`Message`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Role {
    /// Instructions that configure the behavior of the model.
    System,

    /// Input of the user.
    User,

    /// Output of the model.
    Assistant,

    /// Result of a tool call of the model.
    Tool,
}

impl Display for Role {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> FormatResult {
        match self {
            Self::System => write!(formatter, "system"),
            Self::User => write!(formatter, "user"),
            Self::Assistant => write!(formatter, "assistant"),
            Self::Tool => write!(formatter, "tool"),
        }
    }
}

/// Part of the content of a [`Message`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ContentPart {
    /// Text.
    Text(String),

    /// Image, which occupies placeholder tokens that the embeddings of a vision encoder later replace.
    Image {
        /// Number of placeholder tokens that the image occupies.
        token_count: usize,
    },

    /// Audio clip occupying one placeholder per feature from the audio processor.
    Audio {
        /// Number of unpadded features of the clip.
        token_count: usize,
    },

    /// Video sampled at frame boundaries, with one timestamp and one placeholder span per frame.
    Video {
        /// Number of features per sampled frame.
        token_count: usize,

        /// Frame timestamps in whole seconds, in presentation order.
        timestamps: Vec<u64>,
    },
}

/// Call of a [`Tool`] by the model.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    /// Optional identifier that [`Role::Tool`] messages use to refer to this call.
    id: Option<String>,

    /// Name of the called function.
    name: String,

    /// Arguments of the call, which form a JSON object.
    arguments: JsonValue,
}

impl ToolCall {
    /// Creates a call to function `name` with the argument object `arguments`.
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::InvalidConversation`] if `arguments` is not a [`JsonValue::Object`] or any object in it
    /// contains a repeated key.
    pub fn new(name: impl Into<String>, arguments: JsonValue) -> Result<Self, RendererError> {
        let name = name.into();
        if !matches!(arguments, JsonValue::Object(_)) {
            return Err(RendererError::InvalidConversation {
                message: format!("the arguments of the tool call of `{name}` must be a JSON object"),
            });
        }
        if let Some(key) = arguments.duplicate_key() {
            return Err(RendererError::InvalidConversation {
                message: format!("the arguments of the tool call of `{name}` contain the repeated key `{key}`"),
            });
        }

        Ok(Self { id: None, name, arguments })
    }

    /// Returns this [`ToolCall`] with the identifier `id`.
    #[inline]
    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        self.id = Some(id.into());
        self
    }

    /// Returns the identifier of this call, if it has one.
    #[inline]
    pub fn id(&self) -> Option<&str> {
        self.id.as_deref()
    }

    /// Returns the name of the called function.
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the arguments of this call, which form a [`JsonValue::Object`].
    #[inline]
    pub fn arguments(&self) -> &JsonValue {
        &self.arguments
    }
}

/// Tool that a [`Conversation`] declares to the model, which can call it with [`ToolCall`]s.
#[derive(Clone, Debug, PartialEq)]
pub struct Tool {
    /// Name of the function.
    name: String,

    /// Description of the function for the model.
    description: String,

    /// JSON schema of the arguments of the function.
    parameters: JsonValue,

    /// Type of the tool.
    r#type: String,
}

impl Tool {
    /// Creates a [`Tool`] for function `name` with an empty description, an empty object as its parameter schema, and
    /// the type `function`.
    #[inline]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            description: String::new(),
            parameters: JsonValue::Object(Vec::new()),
            r#type: "function".to_string(),
        }
    }

    /// Returns this [`Tool`] with the description `description`.
    #[inline]
    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = description.into();
        self
    }

    /// Returns this [`Tool`] with the JSON schema `parameters` for the arguments of its function.
    #[inline]
    pub fn with_parameters(mut self, parameters: JsonValue) -> Self {
        self.parameters = parameters;
        self
    }

    /// Returns this [`Tool`] with the type `type`.
    #[inline]
    pub fn with_type(mut self, r#type: impl Into<String>) -> Self {
        self.r#type = r#type.into();
        self
    }

    /// Returns the name of the function of this tool.
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the description of this tool.
    #[inline]
    pub fn description(&self) -> &str {
        &self.description
    }

    /// Returns the JSON schema of the arguments of the function of this tool.
    #[inline]
    pub fn parameters(&self) -> &JsonValue {
        &self.parameters
    }

    /// Returns the type of this tool.
    #[inline]
    pub fn r#type(&self) -> &str {
        &self.r#type
    }
}

/// A message in a [`Conversation`]. Equality distinguishes [scalar strings](Self::string_content) from lists of parts
/// because the two can render differently.
#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    /// Author of this message.
    role: Role,

    /// Optional name of the author (e.g., the name of the function that produced a [`Role::Tool`] message).
    name: Option<String>,

    /// Content of this message, in order.
    content: Vec<ContentPart>,

    /// Whether the template receives a string instead of a list of parts.
    string_content: bool,

    /// Optional reasoning of an assistant message, which precedes its content.
    reasoning: Option<String>,

    /// Tool calls of an assistant message, in invocation order.
    tool_calls: Vec<ToolCall>,

    /// Identifier of the [`ToolCall`] whose result a [`Role::Tool`] message holds.
    tool_call_id: Option<String>,

    /// Tokens that a model sampled for an assistant message, which a [`Renderer`] renders in place of the other fields.
    sampled_tokens: Option<Vec<TokenId>>,
}

impl Message {
    /// Creates an empty [`Message`] with `role`.
    #[inline]
    pub fn new(role: Role) -> Self {
        Self {
            role,
            name: None,
            content: Vec::new(),
            string_content: false,
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            sampled_tokens: None,
        }
    }

    /// Creates a [`Message`] whose content is a single string. Some templates omit an empty string in a turn with tool
    /// calls. Use [`Self::with_content_part`] to request an explicit empty text part instead.
    #[inline]
    pub fn text(role: Role, text: impl Into<String>) -> Self {
        Self { string_content: true, content: vec![ContentPart::Text(text.into())], ..Self::new(role) }
    }

    /// Returns this [`Message`] with the author name `name`. Use a non-empty name for a tool result to prevent a later
    /// call with the same identifier from changing its rendered name in Inkling 2 or Muse Glimmer 1.5.
    #[inline]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Appends `part` to the content of this [`Message`]. The resulting content is a list, even if it has one part.
    #[inline]
    pub fn with_content_part(mut self, part: ContentPart) -> Self {
        self.string_content = false;
        self.content.push(part);
        self
    }

    /// Returns this [`Message`] with the reasoning `reasoning`.
    #[inline]
    pub fn with_reasoning(mut self, reasoning: impl Into<String>) -> Self {
        self.reasoning = Some(reasoning.into());
        self
    }

    /// Returns this [`Message`] with `tool_call` appended to its tool calls.
    #[inline]
    pub fn with_tool_call(mut self, tool_call: ToolCall) -> Self {
        self.tool_calls.push(tool_call);
        self
    }

    /// Returns this [`Message`] with the tool call identifier `tool_call_id`.
    #[inline]
    pub fn with_tool_call_id(mut self, tool_call_id: impl Into<String>) -> Self {
        self.tool_call_id = Some(tool_call_id.into());
        self
    }

    /// Returns this [`Message`] with `sampled_tokens`, the tokens that a model sampled for it from the context that
    /// [`Renderer::render_prompt`] returns for the preceding messages, including their stop token if sampling reached
    /// one. A [`Renderer`] then renders exactly these tokens for this message in place of its reasoning, content and
    /// tool calls. Only assistant messages can have sampled tokens. Rendering checks that the tokens are non-empty,
    /// belong to the renderer's vocabulary and end at the first stop token if present. It does not require successful
    /// parsing. See the [crate documentation](crate#sampled-tokens) for the guarantee that this gives.
    #[inline]
    pub fn with_sampled_tokens(mut self, sampled_tokens: Vec<TokenId>) -> Self {
        self.sampled_tokens = Some(sampled_tokens);
        self
    }

    /// Returns the author of this message.
    #[inline]
    pub fn role(&self) -> Role {
        self.role
    }

    /// Returns the name of the author of this message, if it has one.
    #[inline]
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// Returns the content of this message.
    #[inline]
    pub fn content(&self) -> &[ContentPart] {
        &self.content
    }

    /// Returns the scalar string set by [`Self::text`], or [`None`] for a list of parts, even a single text part. Some
    /// templates distinguish these forms when spacing system instructions or omitting an empty assistant block.
    #[inline]
    pub fn string_content(&self) -> Option<&str> {
        match self.content.as_slice() {
            [ContentPart::Text(text)] if self.string_content => Some(text),
            _ => None,
        }
    }

    /// Returns the reasoning of this message, if it has any.
    #[inline]
    pub fn reasoning(&self) -> Option<&str> {
        self.reasoning.as_deref()
    }

    /// Returns the tool calls of this message.
    #[inline]
    pub fn tool_calls(&self) -> &[ToolCall] {
        &self.tool_calls
    }

    /// Returns the identifier of the [`ToolCall`] whose result this message holds, if it has one.
    #[inline]
    pub fn tool_call_id(&self) -> Option<&str> {
        self.tool_call_id.as_deref()
    }

    /// Returns the tokens that a model sampled for this message, if it has any.
    #[inline]
    pub fn sampled_tokens(&self) -> Option<&[TokenId]> {
        self.sampled_tokens.as_deref()
    }

    /// A single decoded text block has no record of its original representation. Prefer a scalar unless the template
    /// would omit an explicit empty block alongside reasoning or tool calls.
    fn normalize_parsed_content(mut self) -> Self {
        self.string_content = matches!(
            self.content.as_slice(),
            [ContentPart::Text(text)] if !text.is_empty() || (self.reasoning.is_none() && self.tool_calls.is_empty()),
        );
        self
    }
}

/// Amount of reasoning that a model should do before it answers.
#[derive(Clone, Debug, PartialEq)]
pub enum ReasoningEffort {
    /// Named level (e.g., `low` or `high`), whose meaning depends on the [`Renderer`].
    Named(String),

    /// Numeric level, whose valid range depends on the [`Renderer`].
    Value(f64),
}

/// Conversation that a [`Renderer`] renders, consisting of messages, declared tools, and a reasoning effort.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Conversation {
    /// Messages of this conversation, in order.
    messages: Vec<Message>,

    /// Tools that this conversation declares to the model.
    tools: Vec<Tool>,

    /// Optional reasoning effort, where [`None`] selects the default effort of the [`Renderer`].
    reasoning_effort: Option<ReasoningEffort>,
}

impl Conversation {
    /// Creates a [`Conversation`] with `messages`, no tools, and the default reasoning effort.
    #[inline]
    pub fn new(messages: Vec<Message>) -> Self {
        Self { messages, ..Self::default() }
    }

    /// Returns this [`Conversation`] with `message` appended to its messages.
    #[inline]
    pub fn with_message(mut self, message: Message) -> Self {
        self.messages.push(message);
        self
    }

    /// Returns this [`Conversation`] with `tool` appended to its declared tools.
    #[inline]
    pub fn with_tool(mut self, tool: Tool) -> Self {
        self.tools.push(tool);
        self
    }

    /// Returns this [`Conversation`] with the reasoning effort `reasoning_effort`.
    #[inline]
    pub fn with_reasoning_effort(mut self, reasoning_effort: ReasoningEffort) -> Self {
        self.reasoning_effort = Some(reasoning_effort);
        self
    }

    /// Returns the messages of this conversation.
    #[inline]
    pub fn messages(&self) -> &[Message] {
        &self.messages
    }

    /// Returns the tools that this conversation declares.
    #[inline]
    pub fn tools(&self) -> &[Tool] {
        &self.tools
    }

    /// Returns the reasoning effort of this conversation, where [`None`] selects the default of the [`Renderer`].
    #[inline]
    pub fn reasoning_effort(&self) -> Option<&ReasoningEffort> {
        self.reasoning_effort.as_ref()
    }
}

/// Output of [`Renderer::render`], which holds the tokens of a [`Conversation`] together with their supervision mask,
/// the token ranges of media placeholders and the token ranges of sampled responses. Each media span excludes the
/// surrounding delimiters and timestamps.
///
/// Each list of spans must be in token order. All spans must be non-empty, within the conversation and disjoint,
/// including across media kinds. Media placeholders must be unsupervised and sampled tokens must be supervised.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct RenderedConversation {
    /// Tokens of the conversation.
    tokens: Vec<TokenId>,

    /// Supervision mask with one entry per token, which is `true` for the tokens that a model is trained to predict.
    supervision: Vec<bool>,

    /// Ranges of [`Self::tokens`] that image placeholders occupy, in order.
    image_spans: Vec<Range<usize>>,

    /// Ranges of audio features, one per clip.
    audio_spans: Vec<Range<usize>>,

    /// Ranges of video features, one per sampled frame.
    video_spans: Vec<Range<usize>>,

    /// Ranges of the [sampled tokens](Message::sampled_tokens) of the messages that have them, in order.
    sampled_spans: Vec<Range<usize>>,
}

impl RenderedConversation {
    /// Creates a [`RenderedConversation`] with no media or sampled spans.
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::InvalidRenderedConversation`] unless `supervision` has one entry per token.
    pub fn new(tokens: Vec<TokenId>, supervision: Vec<bool>) -> Result<Self, RendererError> {
        if supervision.len() != tokens.len() {
            return Err(RendererError::InvalidRenderedConversation {
                message: format!(
                    "supervision length `{}` differs from token count `{}`",
                    supervision.len(),
                    tokens.len(),
                ),
            });
        }

        Ok(Self { tokens, supervision, ..Self::default() })
    }

    /// Sets the placeholder ranges of the images in presentation order.
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::InvalidRenderedConversation`] if the spans violate the [span requirements](Self).
    pub fn with_image_spans(mut self, spans: Vec<Range<usize>>) -> Result<Self, RendererError> {
        self.validate_spans(&spans, Some(MediaKind::Image))?;
        self.image_spans = spans;
        Ok(self)
    }

    /// Sets the placeholder ranges of the audio clips in presentation order.
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::InvalidRenderedConversation`] if the spans violate the [span requirements](Self).
    pub fn with_audio_spans(mut self, spans: Vec<Range<usize>>) -> Result<Self, RendererError> {
        self.validate_spans(&spans, Some(MediaKind::Audio))?;
        self.audio_spans = spans;
        Ok(self)
    }

    /// Sets the placeholder ranges of the video frames in presentation order.
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::InvalidRenderedConversation`] if the spans violate the [span requirements](Self).
    pub fn with_video_spans(mut self, spans: Vec<Range<usize>>) -> Result<Self, RendererError> {
        self.validate_spans(&spans, Some(MediaKind::Video))?;
        self.video_spans = spans;
        Ok(self)
    }

    /// Sets the token ranges of the sampled responses in message order.
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::InvalidRenderedConversation`] if the spans violate the [span requirements](Self).
    pub fn with_sampled_spans(mut self, spans: Vec<Range<usize>>) -> Result<Self, RendererError> {
        self.validate_spans(&spans, None)?;
        self.sampled_spans = spans;
        Ok(self)
    }

    /// Returns the tokens of the conversation.
    #[inline]
    pub fn tokens(&self) -> &[TokenId] {
        &self.tokens
    }

    /// Returns the supervision mask, which has one entry per token and is `true` for the tokens that a model is trained
    /// to predict.
    #[inline]
    pub fn supervision(&self) -> &[bool] {
        &self.supervision
    }

    /// Returns the token ranges that image placeholders occupy, in order.
    #[inline]
    pub fn image_spans(&self) -> &[Range<usize>] {
        &self.image_spans
    }

    /// Returns the token ranges that audio placeholders occupy, one per clip in presentation order.
    #[inline]
    pub fn audio_spans(&self) -> &[Range<usize>] {
        &self.audio_spans
    }

    /// Returns the token ranges that video placeholders occupy, one per frame in presentation order.
    #[inline]
    pub fn video_spans(&self) -> &[Range<usize>] {
        &self.video_spans
    }

    /// Returns the token ranges of the [sampled tokens](Message::sampled_tokens) of the conversation, one per message
    /// that has them, in order. Each range holds exactly the tokens of its message, all of which are supervised. The
    /// context that a renderer adds around them (e.g., a generation prefix) is outside every range.
    #[inline]
    pub fn sampled_spans(&self) -> &[Range<usize>] {
        &self.sampled_spans
    }

    /// Validates replacement spans for one kind of media or, for [`None`], for sampled responses. The supervision check
    /// separates sampled tokens from media, so only spans of other media kinds need an overlap check.
    fn validate_spans(&self, spans: &[Range<usize>], media: Option<MediaKind>) -> Result<(), RendererError> {
        let supervised = media.is_none();
        let (kind, others): (_, &[&[Range<usize>]]) = match media {
            Some(MediaKind::Image) => ("image", &[self.audio_spans(), self.video_spans()]),
            Some(MediaKind::Audio) => ("audio", &[self.image_spans(), self.video_spans()]),
            Some(MediaKind::Video) => ("video", &[self.image_spans(), self.audio_spans()]),
            None => ("sampled", &[]),
        };

        let mut end = 0;
        for span in spans {
            if span.start < end || span.start >= span.end || span.end > self.tokens.len() {
                return Err(RendererError::InvalidRenderedConversation {
                    message: format!(
                        "expected a non-empty {kind} span within `{end}..{}`, got `{span:?}`",
                        self.tokens.len(),
                    ),
                });
            }

            if self.supervision[span.clone()].iter().any(|&value| value != supervised) {
                return Err(RendererError::InvalidRenderedConversation {
                    message: format!("inconsistent supervision for {kind} span `{span:?}`"),
                });
            }

            for other in others {
                let index = other.partition_point(|range| range.end <= span.start);
                if let Some(range) = other.get(index)
                    && range.start < span.end
                {
                    return Err(RendererError::InvalidRenderedConversation {
                        message: format!("{kind} span `{span:?}` overlaps the media span `{range:?}`"),
                    });
                }
            }
            end = span.end;
        }

        Ok(())
    }
}

/// Media feature group that replaces one contiguous span of placeholders.
enum MediaKind {
    Image,
    Audio,
    Video,
}

/// Accumulates tokens and their aligned metadata for one model context.
struct RenderedConversationBuilder {
    /// Conversation under construction.
    output: RenderedConversation,

    /// Whether subsequent tokens come from the model.
    supervised: bool,

    /// Maximum number of tokens, including expanded media.
    capacity: usize,
}

impl RenderedConversationBuilder {
    /// Starts a new rendering with no supervision.
    fn new(capacity: usize) -> Self {
        Self { output: RenderedConversation::default(), supervised: false, capacity }
    }

    /// Sets whether the tokens appended next are supervised.
    fn set_supervised(&mut self, supervised: bool) {
        self.supervised = supervised;
    }

    /// Appends a sequence of token identifiers if it fits in the remaining context.
    fn push_tokens(&mut self, tokens: &[TokenId]) -> Result<(), RendererError> {
        self.validate_capacity(tokens.len())?;
        self.output.tokens.extend_from_slice(tokens);
        self.output.supervision.resize(self.output.tokens.len(), self.supervised);
        Ok(())
    }

    /// Appends ordinary text without interpreting control strings.
    fn push_text(&mut self, tokenizer: &impl Tokenizer, text: &str) -> Result<(), RendererError> {
        if text.is_empty() {
            return Ok(());
        }

        self.push_tokens(&tokenizer.encode_fragment(text, SpecialTokenEncoding::Literal)?)
    }

    /// Reserves a contiguous span for the features from one image, audio clip or video frame.
    fn push_media(&mut self, media: MediaKind, placeholder: TokenId, count: usize) -> Result<(), RendererError> {
        let start = self.output.tokens.len();
        if count == 0 {
            return Err(RendererError::InvalidConversation {
                message: format!("the media span at position {start} must not be empty"),
            });
        }
        self.validate_capacity(count)?;

        let end = start + count;
        self.output.tokens.resize(end, placeholder);
        self.output.supervision.resize(end, false);
        let spans = match media {
            MediaKind::Image => &mut self.output.image_spans,
            MediaKind::Audio => &mut self.output.audio_spans,
            MediaKind::Video => &mut self.output.video_spans,
        };
        spans.push(start..end);
        Ok(())
    }

    /// Appends the sampled `tokens` of the message at `index` verbatim, supervises them and records their span. Returns
    /// the terminating stop token or [`None`] if sampling ended before one. A response can be malformed even when every
    /// token belongs to the vocabulary, so replay checks the identifiers and stop position without parsing.
    fn push_sampled_tokens(
        &mut self,
        tokenizer: &impl Tokenizer,
        tokens: &[TokenId],
        stop_tokens: &[TokenId],
        index: usize,
    ) -> Result<Option<TokenId>, RendererError> {
        let Some(last) = tokens.last() else {
            return Err(RendererError::InvalidConversation {
                message: format!("the sampled tokens of the `assistant` message at index {index} must not be empty"),
            });
        };
        self.validate_capacity(tokens.len())?;

        for (position, &token) in tokens.iter().enumerate() {
            if tokenizer.token_bytes(token).is_none() {
                return Err(RendererError::InvalidConversation {
                    message: format!(
                        "unknown sampled token `{token}` at position {position} of the `assistant` message at index \
                        {index}",
                    ),
                });
            }
            if position + 1 < tokens.len() && stop_tokens.contains(&token) {
                return Err(RendererError::InvalidConversation {
                    message: format!(
                        "the sampled tokens of the `assistant` message at index {index} continue after the stop token \
                        {} at position {position}",
                        describe_token(tokenizer, token),
                    ),
                });
            }
        }

        let start = self.output.tokens.len();
        self.output.tokens.extend_from_slice(tokens);
        self.output.supervision.resize(self.output.tokens.len(), true);
        self.output.sampled_spans.push(start..self.output.tokens.len());
        Ok(Some(*last).filter(|token| stop_tokens.contains(token)))
    }

    /// Returns the completed conversation.
    fn finish(self) -> RenderedConversation {
        self.output
    }

    /// Checks the remaining context before growing the token and supervision buffers.
    fn validate_capacity(&self, count: usize) -> Result<(), RendererError> {
        let start = self.output.tokens.len();
        if count > self.capacity - start {
            return Err(RendererError::InvalidConversation {
                message: format!("cannot append `{count}` tokens at position {start} for capacity `{}`", self.capacity),
            });
        }

        Ok(())
    }
}

/// Finds a reserved token, rejecting ordinary vocabulary entries that merely have the same spelling.
fn special_token(tokenizer: &impl Tokenizer, token: &str) -> Result<TokenId, RendererError> {
    tokenizer
        .token_id(token)
        .filter(|id| tokenizer.is_special(*id))
        .ok_or_else(|| RendererError::MissingSpecialToken { token: token.to_string() })
}

/// Returns a description of `token` for error messages.
fn describe_token(tokenizer: &impl Tokenizer, token: TokenId) -> String {
    match tokenizer.token(token) {
        Some(text) => format!("`{text}`"),
        None => format!("identifier `{token}`"),
    }
}

/// Returns the sampled `tokens` before the first of `stop_tokens`, which must be the last token if there is one.
fn tokens_before_stop_token<'o>(
    tokenizer: &impl Tokenizer,
    tokens: &'o [TokenId],
    stop_tokens: &[TokenId],
) -> Result<&'o [TokenId], RendererError> {
    let Some(end) = tokens.iter().position(|token| stop_tokens.contains(token)) else {
        return Ok(tokens);
    };
    if let Some(token) = tokens.get(end + 1) {
        return Err(RendererError::MalformedResponse {
            message: format!(
                "unexpected token {} at position {} after the stop token",
                describe_token(tokenizer, *token),
                end + 1,
            ),
        });
    }

    Ok(&tokens[..end])
}

/// Returns the position of the first special token in `tokens` at or after `start`, or the length of `tokens` if there
/// is none.
fn next_special_token(tokenizer: &impl Tokenizer, tokens: &[TokenId], start: usize) -> usize {
    let offset = tokens[start..].iter().position(|token| tokenizer.is_special(*token));
    offset.map_or(tokens.len(), |offset| start + offset)
}

/// Validates that only assistant messages carry non-empty reasoning, tool calls or sampled tokens, which every format
/// reserves for model output.
fn validate_message_fields(message: &Message) -> Result<(), RendererError> {
    let role = message.role();
    if role != Role::Assistant {
        if message.reasoning().is_some_and(|reasoning| !reasoning.is_empty()) {
            return Err(RendererError::InvalidConversation {
                message: format!("`{role}` messages cannot have reasoning"),
            });
        }
        if !message.tool_calls().is_empty() {
            return Err(RendererError::InvalidConversation {
                message: format!("`{role}` messages cannot have tool calls"),
            });
        }
        if message.sampled_tokens().is_some() {
            return Err(RendererError::InvalidConversation {
                message: format!("`{role}` messages cannot have sampled tokens"),
            });
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::iter::{once, repeat_n};
    use std::slice::from_ref;

    use pretty_assertions::assert_eq;
    use ryft_tokenizers::{SpecialTokenDecoding, TokenDecoder};

    use super::*;

    /// [`Tokenizer`] with one token per byte, whose identifier is the value of that byte, followed by special tokens.
    pub(super) struct TestTokenizer {
        /// Strings of the tokens indexed by identifier, where bytes outside ASCII are spelled like `<0x80>`.
        tokens: Vec<String>,
    }

    impl TestTokenizer {
        /// Creates a [`TestTokenizer`] with `special_tokens`, whose identifiers are 256 onward in order.
        pub(super) fn new(special_tokens: &[&str]) -> Self {
            let tokens = (0..=u8::MAX)
                .map(|byte| if byte.is_ascii() { char::from(byte).to_string() } else { format!("<0x{byte:02X}>") })
                .chain(special_tokens.iter().map(|token| token.to_string()))
                .collect();
            Self { tokens }
        }
    }

    impl Tokenizer for TestTokenizer {
        type Decoder<'o> = TestTokenDecoder<'o>;

        fn encode_fragment(
            &self,
            text: &str,
            special_tokens: SpecialTokenEncoding,
        ) -> Result<Vec<TokenId>, TokenizerError> {
            let bytes = text.as_bytes();
            let mut tokens = Vec::new();
            let mut position = 0;
            while position < bytes.len() {
                let special_token = match special_tokens {
                    SpecialTokenEncoding::Parse => {
                        (256..self.tokens.len()).find(|id| bytes[position..].starts_with(self.tokens[*id].as_bytes()))
                    }
                    SpecialTokenEncoding::Literal => None,
                };
                match special_token {
                    Some(id) => {
                        tokens.push(id);
                        position += self.tokens[id].len();
                    }
                    None => {
                        tokens.push(TokenId::from(bytes[position]));
                        position += 1;
                    }
                }
            }
            Ok(tokens)
        }

        fn decoder(&self, special_tokens: SpecialTokenDecoding) -> TestTokenDecoder<'_> {
            TestTokenDecoder { tokenizer: self, special_tokens, bytes: Vec::new() }
        }

        fn vocabulary_size(&self) -> usize {
            self.tokens.len()
        }

        fn token_id(&self, token: &str) -> Option<TokenId> {
            self.tokens.iter().position(|candidate| candidate == token)
        }

        fn token(&self, id: TokenId) -> Option<&str> {
            self.tokens.get(id).map(String::as_str)
        }

        fn is_special(&self, id: TokenId) -> bool {
            (256..self.tokens.len()).contains(&id)
        }
    }

    /// [`TokenDecoder`] of a [`TestTokenizer`], which returns all of its text from [`TokenDecoder::finish`].
    pub(super) struct TestTokenDecoder<'o> {
        /// Tokenizer whose tokens this decoder decodes.
        tokenizer: &'o TestTokenizer,

        /// Whether special tokens contribute their strings to the decoded text.
        special_tokens: SpecialTokenDecoding,

        /// Bytes of the tokens decoded so far.
        bytes: Vec<u8>,
    }

    impl TokenDecoder for TestTokenDecoder<'_> {
        fn decode(&mut self, tokens: &[TokenId]) -> Result<String, TokenizerError> {
            let mut bytes = Vec::new();
            for id in tokens {
                match *id {
                    0..256 => bytes.push(*id as u8),
                    _ if self.special_tokens == SpecialTokenDecoding::Skip && self.tokenizer.is_special(*id) => {}
                    _ => match self.tokenizer.tokens.get(*id) {
                        Some(token) => bytes.extend_from_slice(token.as_bytes()),
                        None => {
                            return Err(TokenizerError::Decoding { message: format!("unknown token identifier {id}") });
                        }
                    },
                }
            }

            self.bytes.extend(bytes);
            Ok(String::new())
        }

        fn finish(self) -> String {
            String::from_utf8_lossy(&self.bytes).into_owned()
        }
    }

    /// Returns the tokens of `text`, in which `tokenizer` parses special token strings.
    pub(super) fn tokens(tokenizer: &impl Tokenizer, text: &str) -> Vec<TokenId> {
        tokenizer.encode_fragment(text, SpecialTokenEncoding::Parse).unwrap()
    }

    /// Returns the expected rendering of `segments`, which are texts in which `tokenizer` parses special token strings,
    /// each paired with whether its tokens are supervised, with the image spans `image_spans`.
    pub(super) fn rendered(
        tokenizer: &impl Tokenizer,
        segments: &[(&str, bool)],
        image_spans: Vec<Range<usize>>,
    ) -> Result<RenderedConversation, RendererError> {
        let mut all_tokens = Vec::new();
        let mut supervision = Vec::new();
        for (text, supervised) in segments {
            let segment_tokens = tokens(tokenizer, text);
            supervision.extend(repeat_n(*supervised, segment_tokens.len()));
            all_tokens.extend(segment_tokens);
        }
        RenderedConversation::new(all_tokens, supervision)?.with_image_spans(image_spans)
    }

    /// Returns the supervised tokens of `rendered`, which are the tokens that a model samples.
    pub(super) fn supervised_tokens(rendered: &RenderedConversation) -> Vec<TokenId> {
        rendered
            .tokens()
            .iter()
            .zip(rendered.supervision())
            .filter_map(|(&token, &supervised)| supervised.then_some(token))
            .collect()
    }

    /// Checks that the response at `index` follows its original prompt verbatim and is fully supervised.
    pub(super) fn assert_sampled_response(
        rendered: &RenderedConversation,
        prompt: &RenderedConversation,
        sampled: &[TokenId],
        index: usize,
    ) {
        let start = prompt.tokens().len();
        let span = start..start + sampled.len();
        assert_eq!(&rendered.tokens()[..start], prompt.tokens());
        assert_eq!(rendered.sampled_spans()[index], span);
        assert_eq!(&rendered.tokens()[span.clone()], sampled);
        assert!(rendered.supervision()[span].iter().all(|&supervised| supervised));
    }

    /// Returns an object [`JsonValue`] with `entries`.
    pub(super) fn object(entries: Vec<(&str, JsonValue)>) -> JsonValue {
        JsonValue::Object(entries.into_iter().map(|(key, value)| (key.to_string(), value)).collect())
    }

    #[test]
    fn test_renderer_for_pointer() {
        /// Checks that a pointer type satisfies a generic renderer bound.
        fn accepts_renderer<R: Renderer>() {}

        accepts_renderer::<&dyn Renderer>();
        accepts_renderer::<Box<dyn Renderer>>();
        accepts_renderer::<Rc<dyn Renderer>>();
        accepts_renderer::<Arc<dyn Renderer>>();
    }

    #[test]
    fn test_token_decoder_skip_special_tokens() {
        let tokenizer = TestTokenizer::new(&["</s>"]);
        let mut decoder = tokenizer.decoder(SpecialTokenDecoding::Skip);
        assert_eq!(decoder.decode(&[65, 256]), Ok(String::new()));

        // Skipping known special tokens must still reject unknown identifiers and leave the decoder unchanged.
        assert!(matches!(
            decoder.decode(&[66, 999]),
            Err(TokenizerError::Decoding { message }) if message == "unknown token identifier 999",
        ));
        assert_eq!(decoder.finish(), "A");
    }

    #[test]
    fn test_role_display() {
        assert_eq!(Role::System.to_string(), "system");
        assert_eq!(Role::User.to_string(), "user");
        assert_eq!(Role::Assistant.to_string(), "assistant");
        assert_eq!(Role::Tool.to_string(), "tool");
    }

    #[test]
    fn test_tool_call_new() {
        let tool_call = ToolCall::new("get_weather", object(Vec::new())).unwrap();
        assert_eq!(tool_call.id(), None);

        assert!(matches!(
            ToolCall::new("get_weather", JsonValue::Array(Vec::new())),
            Err(RendererError::InvalidConversation { message })
                if message == "the arguments of the tool call of `get_weather` must be a JSON object",
        ));

        // Repeated keys in nested arguments would let lookup and replay disagree on the value.
        let nested = object(vec![("x", JsonValue::Integer(1)), ("x", JsonValue::Integer(2))]);
        assert!(matches!(
            ToolCall::new("f", object(vec![("items", JsonValue::Array(vec![nested]))])),
            Err(RendererError::InvalidConversation { message })
                if message == "the arguments of the tool call of `f` contain the repeated key `x`",
        ));
    }

    #[test]
    fn test_tool_call_with_id() {
        let tool_call = ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap().with_id("call_1");
        assert_eq!(tool_call.with_id("call_2").id(), Some("call_2"));
    }

    #[test]
    fn test_tool_call_id() {
        let tool_call = ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap();
        assert_eq!(tool_call.with_id("call_1").id(), Some("call_1"));
    }

    #[test]
    fn test_tool_call_name() {
        assert_eq!(ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap().name(), "f");
    }

    #[test]
    fn test_tool_call_arguments() {
        let arguments = JsonValue::Object(vec![("x".to_string(), JsonValue::Integer(1))]);
        assert_eq!(ToolCall::new("f", arguments.clone()).unwrap().arguments(), &arguments);
    }

    #[test]
    fn test_tool_new() {
        let tool = Tool::new("search");
        assert_eq!(tool.description(), "");
        assert_eq!(tool.parameters(), &JsonValue::Object(Vec::new()));
        assert_eq!(tool.r#type(), "function");
    }

    #[test]
    fn test_tool_with_description() {
        let tool = Tool::new("search").with_description("Old").with_description("Searches the web.");
        assert_eq!(tool.description(), "Searches the web.");
    }

    #[test]
    fn test_tool_with_parameters() {
        let parameters = JsonValue::Object(vec![("type".to_string(), JsonValue::String("object".to_string()))]);
        assert_eq!(Tool::new("search").with_parameters(parameters.clone()).parameters(), &parameters);
    }

    #[test]
    fn test_tool_with_type() {
        let tool = Tool::new("search").with_type("custom").with_type("function");
        assert_eq!(tool, Tool::new("search"));
    }

    #[test]
    fn test_tool_name() {
        assert_eq!(Tool::new("get_weather").name(), "get_weather");
    }

    #[test]
    fn test_tool_description() {
        assert_eq!(Tool::new("f").with_description("Description").description(), "Description");
    }

    #[test]
    fn test_tool_parameters() {
        assert_eq!(Tool::new("f").with_parameters(JsonValue::Null).parameters(), &JsonValue::Null);
    }

    #[test]
    fn test_tool_type() {
        assert_eq!(Tool::new("f").with_type("computer").r#type(), "computer");
    }

    #[test]
    fn test_message_new() {
        let message = Message::new(Role::User);
        assert_eq!(message.content(), &[]);
        assert_eq!(message.reasoning(), None);
        assert_eq!(message.sampled_tokens(), None);
    }

    #[test]
    fn test_message_text() {
        let message = Message::text(Role::Assistant, "Hello!");
        assert_eq!(message.role(), Role::Assistant);
        assert_eq!(message.content(), &[ContentPart::Text("Hello!".to_string())]);
    }

    #[test]
    fn test_message_with_name() {
        let result = Message::new(Role::Tool).with_name("f").with_name("search");
        assert_eq!(result.name(), Some("search"));
    }

    #[test]
    fn test_message_with_content_part() {
        let message = Message::text(Role::User, "Look.").with_content_part(ContentPart::Image { token_count: 4 });
        let expected_content = [ContentPart::Text("Look.".to_string()), ContentPart::Image { token_count: 4 }];
        assert_eq!(message.content(), &expected_content);
    }

    #[test]
    fn test_message_with_reasoning() {
        let message = Message::new(Role::Assistant).with_reasoning("First").with_reasoning("Second");
        assert_eq!(message.reasoning(), Some("Second"));
    }

    #[test]
    fn test_message_with_tool_call() {
        let first = ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap();
        let second = ToolCall::new("g", JsonValue::Object(Vec::new())).unwrap();
        let message = Message::new(Role::Assistant).with_tool_call(first.clone()).with_tool_call(second.clone());
        assert_eq!(message.tool_calls(), &[first, second]);
    }

    #[test]
    fn test_message_with_tool_call_id() {
        assert_eq!(Message::new(Role::Tool).with_tool_call_id("call_1").tool_call_id(), Some("call_1"));
    }

    #[test]
    fn test_message_with_sampled_tokens() {
        // Sampled tokens leave the other fields as the caller set them.
        let message = Message::text(Role::Assistant, "Hi").with_sampled_tokens(vec![72, 105, 256]);
        assert_eq!(message.sampled_tokens(), Some([72, 105, 256].as_slice()));
        assert_eq!(message.content(), &[ContentPart::Text("Hi".to_string())]);
    }

    #[test]
    fn test_message_role() {
        assert_eq!(Message::new(Role::System).role(), Role::System);
    }

    #[test]
    fn test_message_name() {
        assert_eq!(Message::new(Role::Assistant).name(), None);
        assert_eq!(Message::new(Role::Assistant).with_name("helper").name(), Some("helper"));
    }

    #[test]
    fn test_message_content() {
        let part = ContentPart::Audio { token_count: 3 };
        let message = Message::new(Role::User).with_content_part(part.clone());
        assert_eq!(message.content(), &[part]);
    }

    #[test]
    fn test_message_string_content() {
        // Templates can give a single text part different spacing from a scalar with the same text.
        let scalar = Message::text(Role::System, "Hi");
        let list = Message::new(Role::System).with_content_part(ContentPart::Text("Hi".to_string()));
        assert_eq!(scalar.content(), list.content());
        assert_eq!(scalar.string_content(), Some("Hi"));
        assert_eq!(list.string_content(), None);
        assert_eq!(scalar.with_content_part(ContentPart::Text("!".to_string())).string_content(), None);
        assert_eq!(Message::text(Role::Assistant, "").string_content(), Some(""));
    }

    #[test]
    fn test_message_reasoning() {
        assert_eq!(Message::new(Role::Assistant).with_reasoning("").reasoning(), Some(""));
    }

    #[test]
    fn test_message_tool_calls() {
        assert_eq!(Message::new(Role::Assistant).tool_calls(), &[]);
    }

    #[test]
    fn test_message_tool_call_id() {
        assert_eq!(Message::new(Role::Tool).tool_call_id(), None);
    }

    #[test]
    fn test_message_sampled_tokens() {
        let message = Message::new(Role::Assistant).with_sampled_tokens(Vec::new());
        assert_eq!(message.sampled_tokens(), Some([].as_slice()));
    }

    #[test]
    fn test_conversation_new() {
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        assert_eq!(conversation.messages(), &[Message::text(Role::User, "Hi")]);
        assert_eq!(Conversation::new(Vec::new()), Conversation::default());
    }

    #[test]
    fn test_conversation_with_message() {
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")])
            .with_message(Message::text(Role::Assistant, "Hello"))
            .with_message(Message::text(Role::User, "Bye"));
        assert_eq!(
            conversation.messages(),
            &[
                Message::text(Role::User, "Hi"),
                Message::text(Role::Assistant, "Hello"),
                Message::text(Role::User, "Bye"),
            ],
        );
    }

    #[test]
    fn test_conversation_with_tool() {
        let conversation = Conversation::default().with_tool(Tool::new("f")).with_tool(Tool::new("g"));
        assert_eq!(conversation.tools(), &[Tool::new("f"), Tool::new("g")]);
    }

    #[test]
    fn test_conversation_with_reasoning_effort() {
        let conversation = Conversation::default()
            .with_reasoning_effort(ReasoningEffort::Named("low".to_string()))
            .with_reasoning_effort(ReasoningEffort::Value(0.5));
        assert_eq!(conversation.reasoning_effort(), Some(&ReasoningEffort::Value(0.5)));
    }

    #[test]
    fn test_conversation_messages() {
        assert_eq!(Conversation::default().messages(), &[]);
    }

    #[test]
    fn test_conversation_tools() {
        assert_eq!(Conversation::default().tools(), &[]);
    }

    #[test]
    fn test_conversation_reasoning_effort() {
        assert_eq!(Conversation::default().reasoning_effort(), None);
        let effort = ReasoningEffort::Named("low".to_string());
        let conversation = Conversation::default().with_reasoning_effort(effort.clone());
        assert_eq!(conversation.reasoning_effort(), Some(&effort));
    }

    #[test]
    fn test_rendered_conversation_new() {
        let rendered = RenderedConversation::new(vec![1, 2], vec![false, true]).unwrap();
        assert!(rendered.image_spans().is_empty());
        assert!(rendered.audio_spans().is_empty());
        assert!(rendered.video_spans().is_empty());
        assert!(rendered.sampled_spans().is_empty());

        assert!(matches!(
            RenderedConversation::new(vec![1, 2], vec![false]),
            Err(RendererError::InvalidRenderedConversation { message })
                if message == "supervision length `1` differs from token count `2`",
        ));
    }

    #[test]
    fn test_rendered_conversation_with_image_spans() {
        let rendered = RenderedConversation::new(vec![1, 2], vec![false; 2]).unwrap();
        let images = rendered.clone().with_image_spans(vec![0..1, 1..2]).unwrap();
        assert_eq!(images.with_image_spans(Vec::new()), Ok(rendered.clone()));

        // All span lists must be in bounds, ordered and non-empty at each entry.
        assert!(matches!(
            rendered.clone().with_image_spans(vec![0..1, 1..3]),
            Err(RendererError::InvalidRenderedConversation { message })
                if message == "expected a non-empty image span within `1..2`, got `1..3`",
        ));
        assert!(matches!(
            rendered.clone().with_image_spans(vec![0..2, 1..2]),
            Err(RendererError::InvalidRenderedConversation { message })
                if message == "expected a non-empty image span within `2..2`, got `1..2`",
        ));
        assert!(matches!(
            rendered.with_image_spans(vec![0..0, 0..1]),
            Err(RendererError::InvalidRenderedConversation { message })
                if message == "expected a non-empty image span within `0..2`, got `0..0`",
        ));
    }

    #[test]
    fn test_rendered_conversation_with_audio_spans() {
        let rendered = RenderedConversation::new(vec![1, 2, 3], vec![false, false, true]).unwrap();
        assert!(matches!(
            rendered.with_audio_spans(vec![0..1, 1..3]),
            Err(RendererError::InvalidRenderedConversation { message })
                if message == "inconsistent supervision for audio span `1..3`",
        ));
    }

    #[test]
    fn test_rendered_conversation_with_video_spans() {
        let rendered = RenderedConversation::new(vec![1; 5], vec![false; 5])
            .unwrap()
            .with_image_spans(vec![0..1, 3..5])
            .unwrap();
        assert!(matches!(
            rendered.with_video_spans(vec![1..2, 2..4]),
            Err(RendererError::InvalidRenderedConversation { message })
                if message == "video span `2..4` overlaps the media span `3..5`",
        ));
    }

    #[test]
    fn test_rendered_conversation_with_sampled_spans() {
        let rendered = RenderedConversation::new(vec![1, 2, 3], vec![true, false, true]).unwrap();
        assert!(matches!(
            rendered.with_sampled_spans(once(0..3).collect()),
            Err(RendererError::InvalidRenderedConversation { message })
                if message == "inconsistent supervision for sampled span `0..3`",
        ));
    }

    #[test]
    fn test_rendered_conversation_tokens() {
        let rendered = RenderedConversation::new(vec![7, 8], vec![true; 2]).unwrap();
        assert_eq!(rendered.tokens(), &[7, 8]);
    }

    #[test]
    fn test_rendered_conversation_supervision() {
        let rendered = RenderedConversation::new(vec![7, 8], vec![false, true]).unwrap();
        assert_eq!(rendered.supervision(), &[false, true]);
    }

    #[test]
    fn test_rendered_conversation_image_spans() {
        let rendered = RenderedConversation::new(vec![7, 8, 9], vec![false; 3]).unwrap();
        assert_eq!(rendered.with_image_spans(vec![0..1, 1..3]).unwrap().image_spans(), &[0..1, 1..3]);
    }

    #[test]
    fn test_rendered_conversation_audio_spans() {
        let rendered = RenderedConversation::new(vec![7; 4], vec![false; 4]).unwrap();
        assert_eq!(rendered.with_audio_spans(vec![0..2, 3..4]).unwrap().audio_spans(), &[0..2, 3..4]);
    }

    #[test]
    fn test_rendered_conversation_video_spans() {
        let rendered = RenderedConversation::new(vec![7; 5], vec![false; 5])
            .unwrap()
            .with_image_spans(once(0..1).collect())
            .unwrap();
        assert_eq!(rendered.with_video_spans(vec![1..3, 3..5]).unwrap().video_spans(), &[1..3, 3..5]);
    }

    #[test]
    fn test_rendered_conversation_sampled_spans() {
        let rendered = RenderedConversation::new(vec![7; 5], vec![false, true, true, false, true]).unwrap();
        assert_eq!(rendered.with_sampled_spans(vec![1..3, 4..5]).unwrap().sampled_spans(), &[1..3, 4..5]);
    }

    #[test]
    fn test_rendered_conversation_builder_push_tokens() {
        let mut rendering = RenderedConversationBuilder::new(2);
        rendering.push_tokens(&[1]).unwrap();
        assert!(matches!(
            rendering.push_text(&TestTokenizer::new(&[]), "ab"),
            Err(RendererError::InvalidConversation { message })
                if message == "cannot append `2` tokens at position 1 for capacity `2`",
        ));

        // The rejected text left room for the last token.
        rendering.push_tokens(&[2]).unwrap();
        assert_eq!(rendering.finish().tokens(), &[1, 2]);
    }

    #[test]
    fn test_rendered_conversation_builder_push_media() {
        let mut rendering = RenderedConversationBuilder::new(6);
        rendering.set_supervised(true);
        rendering.push_tokens(&[1]).unwrap();
        rendering.push_media(MediaKind::Image, 2, 1).unwrap();
        rendering.push_media(MediaKind::Audio, 3, 2).unwrap();
        rendering.push_media(MediaKind::Video, 4, 1).unwrap();

        // Empty spans and spans past the capacity are rejected without changing the rendering.
        assert!(matches!(
            rendering.push_media(MediaKind::Image, 2, 0),
            Err(RendererError::InvalidConversation { message })
                if message == "the media span at position 5 must not be empty",
        ));
        assert!(matches!(
            rendering.push_media(MediaKind::Image, 2, usize::MAX),
            Err(RendererError::InvalidConversation { message })
                if message == format!("cannot append `{}` tokens at position 5 for capacity `6`", usize::MAX),
        ));

        // Media features are never supervised.
        let rendered = rendering.finish();
        assert_eq!(rendered.tokens(), &[1, 2, 3, 3, 4]);
        assert_eq!(rendered.supervision(), &[true, false, false, false, false]);
        assert_eq!(rendered.image_spans(), from_ref(&(1..2)));
        assert_eq!(rendered.audio_spans(), from_ref(&(2..4)));
        assert_eq!(rendered.video_spans(), from_ref(&(4..5)));
    }

    #[test]
    fn test_rendered_conversation_builder_push_sampled_tokens() {
        let tokenizer = TestTokenizer::new(&["</s>", "<eos>"]);
        let mut rendering = RenderedConversationBuilder::new(8);
        rendering.push_tokens(&[1]).unwrap();

        // The stop token that ends the sampled tokens is returned, and nothing if sampling ended before one.
        assert_eq!(rendering.push_sampled_tokens(&tokenizer, &[2, 257], &[256, 257], 1), Ok(Some(257)));
        assert_eq!(rendering.push_sampled_tokens(&tokenizer, &[256], &[256, 257], 3), Ok(Some(256)));
        assert_eq!(rendering.push_sampled_tokens(&tokenizer, &[3, 4], &[256, 257], 5), Ok(None));

        // Empty tokens and a stop token before the last sampled token are rejected without changing the rendering.
        assert!(matches!(
            rendering.push_sampled_tokens(&tokenizer, &[], &[256, 257], 7),
            Err(RendererError::InvalidConversation { message })
                if message == "the sampled tokens of the `assistant` message at index 7 must not be empty",
        ));
        assert!(matches!(
            rendering.push_sampled_tokens(&tokenizer, &[256, 6], &[256, 257], 7),
            Err(RendererError::InvalidConversation { message })
                if message == "the sampled tokens of the `assistant` message at index 7 continue after the stop token \
                    `</s>` at position 0",
        ));

        // An unknown identifier is invalid even if a recognized stop token follows it.
        assert!(matches!(
            rendering.push_sampled_tokens(&tokenizer, &[999, 256], &[256, 257], 7),
            Err(RendererError::InvalidConversation { message })
                if message == "unknown sampled token `999` at position 0 of the `assistant` message at index 7",
        ));
        assert!(matches!(
            rendering.push_sampled_tokens(&tokenizer, &[5, 6, 256], &[256, 257], 7),
            Err(RendererError::InvalidConversation { message })
                if message == "cannot append `3` tokens at position 6 for capacity `8`",
        ));

        // Sampled tokens are supervised whatever the supervision of the tokens around them is.
        rendering.push_tokens(&[7]).unwrap();
        let rendered = rendering.finish();
        assert_eq!(rendered.tokens(), &[1, 2, 257, 256, 3, 4, 7]);
        assert_eq!(rendered.supervision(), &[false, true, true, true, true, true, false]);
        assert_eq!(rendered.sampled_spans(), &[1..3, 3..4, 4..6]);
    }

    #[test]
    fn test_special_token() {
        let tokenizer = TestTokenizer::new(&["<s>", "a"]);
        assert_eq!(special_token(&tokenizer, "<s>"), Ok(256));

        // An ordinary vocabulary entry that has the spelling of a special token is rejected.
        assert!(matches!(
            special_token(&tokenizer, "a"),
            Err(RendererError::MissingSpecialToken { token }) if token == "a",
        ));
        assert!(matches!(
            special_token(&tokenizer, "<t>"),
            Err(RendererError::MissingSpecialToken { token }) if token == "<t>",
        ));
    }

    #[test]
    fn test_describe_token() {
        let tokenizer = TestTokenizer::new(&["</s>"]);
        assert_eq!(describe_token(&tokenizer, 256), "`</s>`");
        assert_eq!(describe_token(&tokenizer, 999), "identifier `999`");
    }

    #[test]
    fn test_tokens_before_stop_token() {
        let tokenizer = TestTokenizer::new(&["<s>", "</s>"]);
        assert_eq!(tokens_before_stop_token(&tokenizer, &[97, 98], &[257]), Ok([97, 98].as_slice()));
        assert_eq!(tokens_before_stop_token(&tokenizer, &[97, 257], &[256, 257]), Ok([97].as_slice()));

        assert!(matches!(
            tokens_before_stop_token(&tokenizer, &[256, 97], &[256, 257]),
            Err(RendererError::MalformedResponse { message })
                if message == "unexpected token `a` at position 1 after the stop token",
        ));
    }

    #[test]
    fn test_next_special_token() {
        let tokenizer = TestTokenizer::new(&["<s>"]);
        assert_eq!(next_special_token(&tokenizer, &[97, 256, 98, 256], 0), 1);
        assert_eq!(next_special_token(&tokenizer, &[97, 256, 98, 256], 1), 1);
        assert_eq!(next_special_token(&tokenizer, &[97, 256, 98, 256], 2), 3);
        assert_eq!(next_special_token(&tokenizer, &[97, 98], 0), 2);
        assert_eq!(next_special_token(&tokenizer, &[97, 98], 2), 2);
    }

    #[test]
    fn test_validate_message_fields() {
        let tool_call = ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap();
        let assistant = Message::new(Role::Assistant).with_reasoning("Hmm.").with_tool_call(tool_call.clone());
        assert_eq!(validate_message_fields(&assistant), Ok(()));
        assert_eq!(validate_message_fields(&Message::new(Role::User).with_reasoning("")), Ok(()));

        assert!(matches!(
            validate_message_fields(&Message::text(Role::User, "Hi").with_reasoning("Hmm.")),
            Err(RendererError::InvalidConversation { message }) if message == "`user` messages cannot have reasoning",
        ));
        assert!(matches!(
            validate_message_fields(&Message::new(Role::Tool).with_tool_call(tool_call)),
            Err(RendererError::InvalidConversation { message }) if message == "`tool` messages cannot have tool calls",
        ));

        // Only assistant messages have sampled tokens. Rendering them is what rejects empty ones.
        assert_eq!(validate_message_fields(&Message::new(Role::Assistant).with_sampled_tokens(vec![1])), Ok(()));
        assert_eq!(validate_message_fields(&Message::new(Role::Assistant).with_sampled_tokens(Vec::new())), Ok(()));
        assert!(matches!(
            validate_message_fields(&Message::text(Role::User, "Hi").with_sampled_tokens(vec![1])),
            Err(RendererError::InvalidConversation { message })
                if message == "`user` messages cannot have sampled tokens",
        ));
    }
}
