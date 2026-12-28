//! Inputs to a [renderer](crate::Renderer). A [`Conversation`] keeps the original order of the [`MessagePart`]s
//! in each [`Message`], including calls and results of the [`Tool`]s it declares.

use std::collections::HashMap;
use std::fmt::{Display, Formatter, Result as FormatResult};
use std::iter::repeat_n;
use std::slice::from_ref;

use crate::TokenId;
use crate::renderers::json::{JsonError, JsonValue};
use crate::renderers::{RenderedConversation, RendererError, unsupported};

/// Role of the author of a [`Message`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Role {
    /// Instructions that configure the behavior of the model.
    System,

    /// Instructions from the application developer.
    Developer,

    /// Input of the user.
    User,

    /// Output of the model.
    Assistant,

    /// Tools that the model called. The parts of these messages are [`ToolResult`]s.
    Tool,
}

impl Display for Role {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> FormatResult {
        match self {
            Self::System => write!(formatter, "system"),
            Self::Developer => write!(formatter, "developer"),
            Self::User => write!(formatter, "user"),
            Self::Assistant => write!(formatter, "assistant"),
            Self::Tool => write!(formatter, "tool"),
        }
    }
}

/// One sampled frame of a [video](ContentPart::Video). The number of features can vary between frames.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct VideoFrame {
    /// Presentation time in whole seconds.
    timestamp: u64,

    /// Number of unpadded features of the frame.
    token_count: usize,
}

impl VideoFrame {
    /// Creates a frame at `timestamp` seconds with `token_count` feature tokens, excluding timestamps and delimiters.
    #[inline]
    pub fn new(timestamp: u64, token_count: usize) -> Self {
        Self { timestamp, token_count }
    }

    /// Returns the presentation time of this frame in whole seconds.
    #[inline]
    pub fn timestamp(&self) -> u64 {
        self.timestamp
    }

    /// Returns the number of feature tokens that this frame occupies.
    #[inline]
    pub fn token_count(&self) -> usize {
        self.token_count
    }
}

/// Part of the content of a [`Message`] or a [`ToolResult`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ContentPart {
    /// Text.
    Text(String),

    /// Image, which occupies placeholder tokens that the embeddings of a vision encoder later replace.
    Image {
        /// Number of placeholder tokens that the image occupies.
        token_count: usize,
    },

    /// Image whose feature rows the renderer separates with markers. Dimensions count features after processing,
    /// excluding the markers. Each row occupies one of the [image spans](RenderedConversation::image_spans).
    ImageGrid {
        /// Number of rows.
        rows: usize,

        /// Number of feature tokens per row.
        columns: usize,
    },

    /// Audio clip occupying one placeholder per feature from the audio processor.
    Audio {
        /// Number of unpadded features of the clip.
        token_count: usize,
    },

    /// Video with one [placeholder span](RenderedConversation::video_spans) per frame.
    Video {
        /// Sampled frames in presentation order. Consecutive frames may have the same timestamp.
        frames: Vec<VideoFrame>,
    },
}

impl ContentPart {
    /// Creates a [video](Self::Video) with `token_count` feature tokens per frame. Supply the `timestamps` in whole
    /// seconds in presentation order.
    #[inline]
    pub fn video(token_count: usize, timestamps: impl IntoIterator<Item = u64>) -> Self {
        Self::Video {
            frames: timestamps.into_iter().map(|timestamp| VideoFrame::new(timestamp, token_count)).collect(),
        }
    }
}

/// Call of a [`Tool`] by the model.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    /// Optional identifier that the [`ToolResult`] uses to refer to this call.
    id: Option<String>,

    /// Name of the called function.
    name: String,

    /// Arguments of the call, which form a JSON object.
    arguments: JsonValue,

    /// Original spelling when the caller provided a JSON string and the template can reproduce it.
    arguments_json: Option<Box<str>>,
}

impl ToolCall {
    /// Creates a call to function `name` with the argument object `arguments`.
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::InvalidConversation`] if `arguments` is not a [`JsonValue::Object`] or any object in it
    /// contains a repeated key.
    #[inline]
    pub fn new(name: impl Into<String>, arguments: JsonValue) -> Result<Self, RendererError> {
        Self::from_arguments(name.into(), arguments, None)
    }

    /// Creates a call to `name` with one JSON object and preserves the spelling of `source`, including whitespace.
    /// Use [`Self::arguments_json`] to recover the string. The built-in renderers use the parsed [`Self::arguments`].
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::Json`] for invalid JSON or repeated keys, even inside nested objects, and
    /// [`RendererError::InvalidConversation`] if the value is not an object.
    pub fn from_json(name: impl Into<String>, source: impl Into<String>) -> Result<Self, RendererError> {
        let source = source.into();
        let arguments = JsonValue::parse_unique(&source)?;
        Self::from_arguments(name.into(), arguments, Some(source.into_boxed_str()))
    }

    /// Checks the shape of a call. Parsing a verbatim source already checked the uniqueness of its keys.
    fn from_arguments(
        name: String,
        arguments: JsonValue,
        arguments_json: Option<Box<str>>,
    ) -> Result<Self, RendererError> {
        if !matches!(arguments, JsonValue::Object(_)) {
            return Err(RendererError::InvalidConversation {
                message: format!("the arguments of the tool call of `{name}` must be a JSON object"),
            });
        }

        if arguments_json.is_none()
            && let Some(key) = arguments.duplicate_key()
        {
            return Err(RendererError::InvalidConversation {
                message: format!("the arguments of the tool call of `{name}` contain the repeated key `{key}`"),
            });
        }

        Ok(Self { id: None, name, arguments, arguments_json })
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

    /// Returns the exact JSON string supplied to [`Self::from_json`], or [`None`] for structured arguments.
    #[inline]
    pub fn arguments_json(&self) -> Option<&str> {
        self.arguments_json.as_deref()
    }
}

/// Output of a [`ToolResult`].
#[derive(Clone, Debug, PartialEq)]
pub enum ToolOutput {
    /// Text and media, in order.
    Content(Vec<ContentPart>),

    /// JSON value, which the format spells in its own way (e.g., Gemma 4 writes object keys without quotes).
    Json(JsonValue),
}

impl From<&str> for ToolOutput {
    #[inline]
    fn from(text: &str) -> Self {
        Self::from(text.to_string())
    }
}

impl From<String> for ToolOutput {
    #[inline]
    fn from(text: String) -> Self {
        Self::Content(vec![ContentPart::Text(text)])
    }
}

impl From<Vec<ContentPart>> for ToolOutput {
    #[inline]
    fn from(content: Vec<ContentPart>) -> Self {
        Self::Content(content)
    }
}

impl From<JsonValue> for ToolOutput {
    #[inline]
    fn from(value: JsonValue) -> Self {
        Self::Json(value)
    }
}

/// Result of a [`ToolCall`], which is a part of a [`Role::Tool`] message.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolResult {
    /// Optional identifier of the call.
    call_id: Option<String>,

    /// Optional name of the called function.
    name: Option<String>,

    /// Output of the function.
    output: ToolOutput,

    /// Whether the call failed.
    is_error: bool,
}

impl ToolResult {
    /// Creates the result of a successful call from its `output`, which can be a string, a list of [`ContentPart`]s or
    /// a [`JsonValue`].
    #[inline]
    pub fn new(output: impl Into<ToolOutput>) -> Self {
        Self { call_id: None, name: None, output: output.into(), is_error: false }
    }

    /// Returns this [`ToolResult`] with `call_id`, the [identifier](ToolCall::with_id) of the call.
    #[inline]
    pub fn with_call_id(mut self, call_id: impl Into<String>) -> Self {
        self.call_id = Some(call_id.into());
        self
    }

    /// Returns this [`ToolResult`] with the function name `name`. Use a non-empty name to prevent a later call with the
    /// same identifier from changing the rendered name in Inkling 2 or Muse Glimmer 1.5.
    #[inline]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Returns this [`ToolResult`] with `is_error`, which determines whether the call failed.
    #[inline]
    pub fn with_is_error(mut self, is_error: bool) -> Self {
        self.is_error = is_error;
        self
    }

    /// Returns the identifier of the call, if this result has one.
    #[inline]
    pub fn call_id(&self) -> Option<&str> {
        self.call_id.as_deref()
    }

    /// Returns the name of the called function, if this result has one.
    #[inline]
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// Returns the output of the function.
    #[inline]
    pub fn output(&self) -> &ToolOutput {
        &self.output
    }

    /// Returns whether the call failed.
    #[inline]
    pub fn is_error(&self) -> bool {
        self.is_error
    }
}

/// Function that a [`Conversation`] declares on its own or in a [`ToolNamespace`]. A [`ToolCall`] supplies arguments
/// to the function, and a [`ToolResult`] carries its output.
#[derive(Clone, Debug, PartialEq)]
pub struct Tool {
    /// Name of the function.
    name: String,

    /// Description of the function for the model.
    description: String,

    /// JSON schema of the arguments of the function.
    parameters: JsonValue,

    /// Optional JSON schema of the value returned by the function.
    return_schema: Option<JsonValue>,

    /// Whether to defer loading the function, where [`None`] leaves the choice to its namespace.
    defer_loading: Option<bool>,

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
            return_schema: None,
            defer_loading: None,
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

    /// Declares the JSON schema of the value that this function returns. The template determines which fields the
    /// model sees. The renderer does not check the [`ToolOutput`] of a call against this schema.
    #[inline]
    pub fn with_return_schema(mut self, schema: JsonValue) -> Self {
        self.return_schema = Some(schema);
        self
    }

    /// Requests deferred loading of this function's declaration when `defer_loading` is `true`. In a deferred
    /// [`ToolNamespace`], some templates distinguish an explicit `false` from an omitted flag.
    #[inline]
    pub fn with_defer_loading(mut self, defer_loading: bool) -> Self {
        self.defer_loading = Some(defer_loading);
        self
    }

    /// Sets the type tag that some templates write for this function. Use [`ToolNamespace`] to declare a namespace
    /// with member functions.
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

    /// Returns the declared schema of the return value, or [`None`] if the declaration omits it.
    #[inline]
    pub fn return_schema(&self) -> Option<&JsonValue> {
        self.return_schema.as_ref()
    }

    /// Returns the explicit loading preference of this function, or [`None`] to inherit the namespace's preference.
    #[inline]
    pub fn defer_loading(&self) -> Option<bool> {
        self.defer_loading
    }

    /// Returns the type of this tool.
    #[inline]
    pub fn r#type(&self) -> &str {
        &self.r#type
    }
}

/// A group of functions that the model can call by qualified name (e.g., `travel.weather`). Each member has its local
/// name (e.g., `weather`). A namespace can contain only [`Tool`]s, so namespaces cannot nest.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolNamespace {
    /// Name that qualifies the functions of this namespace.
    name: String,

    /// Description of the namespace for the model.
    description: String,

    /// Member functions in declaration order.
    tools: Vec<Tool>,

    /// Whether the model should discover functions in this namespace on demand.
    defer_loading: bool,
}

impl ToolNamespace {
    /// Creates an empty namespace with the given name, an empty description and eager loading.
    #[inline]
    pub fn new(name: impl Into<String>) -> Self {
        Self { name: name.into(), description: String::new(), tools: Vec::new(), defer_loading: false }
    }

    /// Returns this namespace with the description `description`.
    #[inline]
    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = description.into();
        self
    }

    /// Appends `tool` to this namespace's functions.
    #[inline]
    pub fn with_tool(mut self, tool: Tool) -> Self {
        self.tools.push(tool);
        self
    }

    /// Requests deferred loading of this namespace's functions when `defer_loading` is `true`. The template determines
    /// how this interacts with each member's [loading preference](Tool::with_defer_loading).
    #[inline]
    pub fn with_defer_loading(mut self, defer_loading: bool) -> Self {
        self.defer_loading = defer_loading;
        self
    }

    /// Returns the name of this namespace.
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the description of this namespace.
    #[inline]
    pub fn description(&self) -> &str {
        &self.description
    }

    /// Returns the member functions in declaration order.
    #[inline]
    pub fn tools(&self) -> &[Tool] {
        &self.tools
    }

    /// Returns whether this namespace requests deferred loading.
    #[inline]
    pub fn defer_loading(&self) -> bool {
        self.defer_loading
    }
}

/// One entry in [`Conversation::tools`]. Every member of a namespace shares the index of its declaration in
/// [`Region::ToolDeclaration`](crate::renderers::Region::ToolDeclaration).
#[derive(Clone, Debug, PartialEq)]
pub enum ToolDeclaration {
    /// A standalone function.
    Function(Tool),

    /// A namespace and its member functions.
    Namespace(ToolNamespace),
}

impl ToolDeclaration {
    /// Returns the function for a format that cannot represent namespaces.
    pub(super) fn function(&self, format: &str) -> Result<&Tool, RendererError> {
        match self {
            Self::Function(tool) => Ok(tool),
            Self::Namespace(_) => Err(unsupported(format, "tool namespaces")),
        }
    }
}

impl From<Tool> for ToolDeclaration {
    #[inline]
    fn from(tool: Tool) -> Self {
        Self::Function(tool)
    }
}

impl From<ToolNamespace> for ToolDeclaration {
    #[inline]
    fn from(namespace: ToolNamespace) -> Self {
        Self::Namespace(namespace)
    }
}

/// Part of a [`Message`].
#[derive(Clone, Debug, PartialEq)]
pub enum MessagePart {
    /// Text or media that the message is about, such as the question of a user or the answer of the model.
    Content(ContentPart),

    /// Update for the user that the model writes while it is still working (e.g., before a tool call).
    Commentary(String),

    /// Reasoning of the model, which is not meant for the user.
    Reasoning(String),

    /// Call of a tool by the model.
    ToolCall(ToolCall),

    /// Result of a tool call.
    ToolResult(ToolResult),
}

/// Exact tokens of an assistant response, including any part of the response that the caller supplied before sampling.
/// Attach these tokens to a [`Message`] with [`Message::with_response_tokens`] to replay the model's context.
///
/// The authored prefix can include both supervised tokens and delimiters supplied as context. Only the tokens that
/// follow it belong to the [sampled span](RenderedConversation::sampled_spans), even when the whole response is
/// supervised. For example, the caller may write `h` and the model may sample `i`. Re-encoding the text `hi` could
/// merge the two tokens and lose the boundary between them.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ResponseTokens {
    /// Tokens following the prompt for the preceding messages, in order.
    tokens: Vec<TokenId>,

    /// Supervision copied from the prompt for the tokens before the sample. All sampled tokens are supervised.
    prefix_supervision: Box<[bool]>,
}

impl ResponseTokens {
    /// Creates [`ResponseTokens`] for a fully sampled response. Include the stop token if the model sampled one.
    /// Rendering checks the vocabulary, stop tokens and that the response has at least one sampled token.
    #[inline]
    pub fn new(sampled_tokens: Vec<TokenId>) -> Self {
        Self { tokens: sampled_tokens, prefix_supervision: Box::default() }
    }

    /// Creates [`ResponseTokens`] for a continuation of an authored message. Render both prompts with the same
    /// renderer, settings, tokenizer and history. Only the additional tokens in `prompt` and their supervision
    /// are copied.
    ///
    /// # Parameters
    ///
    ///   - `base`: Prompt for the messages preceding the assistant message.
    ///   - `prompt`: Prompt after appending the [incomplete](Message::with_is_complete) assistant message.
    ///   - `sampled_tokens`: Tokens the model sampled from `prompt`, including any sampled stop token. If sampling
    ///     resumes after an interruption, use [`Self::append_sampled_tokens`] for the additional tokens.
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::InvalidRenderedConversation`] if `base` differs from the start of `prompt`, their media
    /// spans, image groups or sampled spans differ, or `sampled_tokens` is empty.
    pub fn from_prompts(
        base: &RenderedConversation,
        prompt: &RenderedConversation,
        sampled_tokens: Vec<TokenId>,
    ) -> Result<Self, RendererError> {
        if !prompt.tokens().starts_with(base.tokens()) || !prompt.supervision().starts_with(base.supervision()) {
            return Err(RendererError::InvalidRenderedConversation {
                message: "the continued prompt must start with the original tokens and supervision".to_string(),
            });
        }

        if !base.image_groups().eq(prompt.image_groups())
            || base.audio_spans() != prompt.audio_spans()
            || base.video_spans() != prompt.video_spans()
            || base.sampled_spans() != prompt.sampled_spans()
        {
            return Err(RendererError::InvalidRenderedConversation {
                message: "the continued prompt must preserve exactly the original media and sampled spans".to_string(),
            });
        }

        if sampled_tokens.is_empty() {
            return Err(RendererError::InvalidRenderedConversation {
                message: "the response tokens must include at least one sampled token".to_string(),
            });
        }

        let start = base.tokens().len();
        let prefix = &prompt.tokens()[start..];
        if prefix.is_empty() {
            return Ok(Self::new(sampled_tokens));
        }

        let tokens = [prefix, &sampled_tokens].concat();
        Ok(Self { tokens, prefix_supervision: prompt.supervision()[start..].into() })
    }

    /// Returns the [prefix](Self::prefix_tokens) followed by the [sample](Self::sampled_tokens).
    #[inline]
    pub fn tokens(&self) -> &[TokenId] {
        &self.tokens
    }

    /// Returns the tokens that the incomplete assistant message added to the prompt before sampling began.
    /// These include any delimiters the renderer supplied for that message. A fully sampled response has no prefix.
    #[inline]
    pub fn prefix_tokens(&self) -> &[TokenId] {
        &self.tokens[..self.prefix_supervision.len()]
    }

    /// Returns just the tokens the model sampled, including any sampled stop token.
    #[inline]
    pub fn sampled_tokens(&self) -> &[TokenId] {
        &self.tokens[self.prefix_supervision.len()..]
    }

    /// Iterates over the supervision mask in the order of [`Self::tokens`]. The [prefix](Self::prefix_tokens) retains
    /// the supervision it had in the prompt. Every [sampled token](Self::sampled_tokens) is supervised.
    ///
    /// For example, Muse Glimmer 1.5 supervises an authored tool call and then opens the next assistant block as
    /// unsupervised context. Both the call and the opener belong to the prefix.
    #[inline]
    pub fn supervision(&self) -> impl Iterator<Item = bool> {
        self.prefix_supervision.iter().copied().chain(repeat_n(true, self.sampled_tokens().len()))
    }

    /// Appends the tokens sampled after resuming this response, keeping the original sampling boundary. Rendering
    /// checks that the combined sample ends at its first stop token if it has one.
    #[inline]
    pub fn append_sampled_tokens(&mut self, tokens: &[TokenId]) {
        self.tokens.extend_from_slice(tokens);
    }
}

/// A message in a [`Conversation`].
///
/// A message is a list of [`MessagePart`]s. Each `with_*` function for a part appends it, so the message has its parts
/// in the order in which you append them. System, developer and user messages contain only content, tool messages
/// contain only tool results, and assistant messages can contain every part except tool results.
///
/// Equality distinguishes [scalar strings](Self::string_content) from lists of content parts because the two can render
/// differently. Appending parts preserves any [response tokens](Self::response_tokens). The renderer replays those
/// tokens even if the parts change. Use [`Self::without_response_tokens`] to render the revised parts.
///
/// # Example
///
/// ```rust
/// # use ryft_sequences::{JsonValue, Message, MessagePart, RendererError, Role, ToolCall, ToolResult};
/// # fn main() -> Result<(), RendererError> {
/// let call = ToolCall::new("weather", JsonValue::parse(r#"{"city": "Paris"}"#)?)?.with_id("call_1");
/// let messages = [
///     Message::text(Role::User, "Do I need an umbrella in Paris?"),
///     Message::new(Role::Assistant)
///         .with_reasoning("The weather decides that.")
///         .with_commentary("Let me check the weather.")
///         .with_tool_call(call),
///     Message::new(Role::Tool).with_tool_result(ToolResult::new("Rain").with_call_id("call_1")),
///     Message::text(Role::Assistant, "Yes."),
/// ];
/// assert_eq!(messages[1].parts()[0], MessagePart::Reasoning("The weather decides that.".to_string()));
/// assert_eq!(messages[1].tool_calls().next().unwrap().name(), "weather");
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    /// Author of this message.
    role: Role,

    /// Optional name of the author.
    name: Option<String>,

    /// Parts of this message, in order.
    parts: Vec<MessagePart>,

    /// Whether the template receives the content as a string instead of a list of parts.
    string_content: bool,

    /// Whether this message is finished, as opposed to one that the model continues.
    is_complete: bool,

    /// Tokens that the [renderer](crate::Renderer) replays in place of the assistant message's parts.
    response_tokens: Option<ResponseTokens>,
}

impl Message {
    /// Creates an empty [`Message`] with `role`.
    #[inline]
    pub fn new(role: Role) -> Self {
        Self { role, name: None, parts: Vec::new(), string_content: false, is_complete: true, response_tokens: None }
    }

    /// Creates a [`Message`] whose only part is `text`, like [`Self::with_text`].
    #[inline]
    pub fn text(role: Role, text: impl Into<String>) -> Self {
        Self::new(role).with_text(text)
    }

    /// Builds an assistant message from parsed parts. The tokens do not record the choice of a string or a list.
    /// Keep an empty text alongside other parts as a list because a template could otherwise omit it.
    pub(super) fn from_parsed_parts(parts: Vec<MessagePart>, is_complete: bool) -> Self {
        let mut message = Self { parts, is_complete, ..Self::new(Role::Assistant) };
        message.string_content = {
            let mut content = message.content();
            matches!(
                (content.next(), content.next()),
                (Some(ContentPart::Text(text)), None) if !text.is_empty() || message.parts.len() == 1,
            )
        };
        message
    }

    /// Returns this [`Message`] with the author name `name`. Tool messages have no name because each [`ToolResult`]
    /// has [its own](ToolResult::with_name).
    #[inline]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Appends `text` to this [`Message`]. If the message has no other content, its content is a single
    /// [string](Self::string_content), which some templates omit if it is empty and accompanies other parts. Use
    /// [`Self::with_content_part`] to request an explicit empty text part instead. If this message has response
    /// tokens, call [`Self::without_response_tokens`] to render the new text.
    #[inline]
    pub fn with_text(mut self, text: impl Into<String>) -> Self {
        let is_only_content = self.content().next().is_none();
        self.string_content = is_only_content;
        self.parts.push(MessagePart::Content(ContentPart::Text(text.into())));
        self
    }

    /// Appends the content `part` to this [`Message`]. The resulting content is a list, even if it has one part.
    #[inline]
    pub fn with_content_part(mut self, part: ContentPart) -> Self {
        self.string_content = false;
        self.parts.push(MessagePart::Content(part));
        self
    }

    /// Appends `commentary` to this [`Message`].
    #[inline]
    pub fn with_commentary(mut self, commentary: impl Into<String>) -> Self {
        self.parts.push(MessagePart::Commentary(commentary.into()));
        self
    }

    /// Appends `reasoning` to this [`Message`].
    #[inline]
    pub fn with_reasoning(mut self, reasoning: impl Into<String>) -> Self {
        self.parts.push(MessagePart::Reasoning(reasoning.into()));
        self
    }

    /// Appends `tool_call` to this [`Message`]. The call can supply the name of a later tool result even when the
    /// renderer replays [response tokens](Self::response_tokens) in place of the parts.
    #[inline]
    pub fn with_tool_call(mut self, tool_call: ToolCall) -> Self {
        self.parts.push(MessagePart::ToolCall(tool_call));
        self
    }

    /// Appends `tool_result` to this [`Message`]. A message can hold the results of several calls.
    #[inline]
    pub fn with_tool_result(mut self, tool_result: ToolResult) -> Self {
        self.parts.push(MessagePart::ToolResult(tool_result));
        self
    }

    /// Returns this [`Message`] with `is_complete`, which is `true` by default. Set it to `false` for the start of a
    /// response that the model should continue. An incomplete message must be the last one of its conversation, come
    /// from the assistant, and have at least one part or [sampled tokens](Self::with_sampled_tokens) without a stop
    /// token. See [`Renderer::render_prompt`](crate::renderers::Renderer::render_prompt) for examples.
    #[inline]
    pub fn with_is_complete(mut self, is_complete: bool) -> Self {
        self.is_complete = is_complete;
        self
    }

    /// Returns this [`Message`] with the tokens that the model sampled from the
    /// [prompt](crate::Renderer::render_prompt) for the preceding messages. Include the stop token if sampling
    /// reached one. This replaces any previous response tokens. If the model continued an authored prefix, use
    /// [`Self::with_response_tokens`] with [`ResponseTokens::from_prompts`] to keep that prefix.
    ///
    /// Only assistant messages can have sampled tokens. Rendering checks that the tokens are non-empty, belong to the
    /// renderer's vocabulary and end at the first stop token if present. Parsing may fail without affecting the
    /// [replay guarantee](crate::renderers#sampled-tokens).
    #[inline]
    pub fn with_sampled_tokens(self, sampled_tokens: Vec<TokenId>) -> Self {
        self.with_response_tokens(ResponseTokens::new(sampled_tokens))
    }

    /// Sets the exact tokens that the renderer replays for this assistant message, replacing any previous response
    /// tokens. The parts and [completion state](Self::is_complete) stay unchanged. Tool calls in the parts can still
    /// supply names for later tool results.
    #[inline]
    pub fn with_response_tokens(mut self, response_tokens: ResponseTokens) -> Self {
        self.response_tokens = Some(response_tokens);
        self
    }

    /// Removes the response tokens so the renderer uses the message's parts again.
    #[inline]
    pub fn without_response_tokens(mut self) -> Self {
        self.response_tokens = None;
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

    /// Returns the parts of this message.
    #[inline]
    pub fn parts(&self) -> &[MessagePart] {
        &self.parts
    }

    /// Returns the content among the [parts](Self::parts) of this message.
    #[inline]
    pub fn content(&self) -> impl Iterator<Item = &ContentPart> {
        self.parts
            .iter()
            .filter_map(|part| if let MessagePart::Content(content) = part { Some(content) } else { None })
    }

    /// Returns the string set by [`Self::text`] or [`Self::with_text`] if it is the only content of this message, or
    /// [`None`] for a list of content parts, even a single text part. Some templates distinguish these forms when
    /// spacing system instructions or omitting an empty assistant block.
    #[inline]
    pub fn string_content(&self) -> Option<&str> {
        match self.content().next() {
            Some(ContentPart::Text(text)) if self.string_content => Some(text),
            _ => None,
        }
    }

    /// Returns the commentary among the [parts](Self::parts) of this message.
    #[inline]
    pub fn commentary(&self) -> impl Iterator<Item = &str> {
        self.parts
            .iter()
            .filter_map(|part| if let MessagePart::Commentary(text) = part { Some(&**text) } else { None })
    }

    /// Returns the reasoning among the [parts](Self::parts) of this message.
    #[inline]
    pub fn reasoning(&self) -> impl Iterator<Item = &str> {
        self.parts
            .iter()
            .filter_map(|part| if let MessagePart::Reasoning(text) = part { Some(&**text) } else { None })
    }

    /// Returns the tool calls among the [parts](Self::parts) of this message.
    #[inline]
    pub fn tool_calls(&self) -> impl Iterator<Item = &ToolCall> {
        self.parts
            .iter()
            .filter_map(|part| if let MessagePart::ToolCall(call) = part { Some(call) } else { None })
    }

    /// Returns the tool results among the [parts](Self::parts) of this message.
    #[inline]
    pub fn tool_results(&self) -> impl Iterator<Item = &ToolResult> {
        self.parts
            .iter()
            .filter_map(|part| if let MessagePart::ToolResult(result) = part { Some(result) } else { None })
    }

    /// Returns whether this message is finished, as opposed to one that the model [continues](Self::with_is_complete).
    #[inline]
    pub fn is_complete(&self) -> bool {
        self.is_complete
    }

    /// Returns the tokens that a model sampled for this message, excluding any authored prefix.
    #[inline]
    pub fn sampled_tokens(&self) -> Option<&[TokenId]> {
        self.response_tokens.as_ref().map(ResponseTokens::sampled_tokens)
    }

    /// Returns the exact response tokens, including any authored prefix, if supplied.
    #[inline]
    pub fn response_tokens(&self) -> Option<&ResponseTokens> {
        self.response_tokens.as_ref()
    }

    /// Returns whether the model wrote this message, or its start, in response to a prompt. The tokens of such
    /// a message follow the exact prompt for the messages before it.
    pub(super) fn is_response(&self) -> bool {
        self.response_tokens.is_some() || !self.is_complete
    }

    /// Returns the index of the part that the model continues, which is the last part of an incomplete message,
    /// or [`None`] if the message is complete or that part is a tool call, which has no open form.
    pub(super) fn open_part(&self) -> Option<usize> {
        match self.parts.last() {
            None | Some(MessagePart::ToolCall(_)) => None,
            Some(_) => (!self.is_complete).then(|| self.parts.len() - 1),
        }
    }
}

/// Amount of reasoning that a model should do before it answers.
#[derive(Clone, Debug, PartialEq)]
pub enum ReasoningEffort {
    /// Named level (e.g., `low` or `high`), whose meaning depends on the [`Renderer`](crate::Renderer).
    Named(String),

    /// Numeric level, whose valid range depends on the [`Renderer`](crate::Renderer).
    Value(f64),
}

/// Messages, tool declarations and reasoning effort supplied to a [`Renderer`](crate::Renderer).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Conversation {
    /// Messages of this conversation, in order.
    messages: Vec<Message>,

    /// Functions and namespaces that this conversation declares to the model.
    tools: Vec<ToolDeclaration>,

    /// Optional reasoning effort, where [`None`] selects the renderer's default.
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

    /// Appends a standalone [`Tool`] or a [`ToolNamespace`] to this conversation's declarations.
    #[inline]
    pub fn with_tool(mut self, tool: impl Into<ToolDeclaration>) -> Self {
        self.tools.push(tool.into());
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

    /// Returns the functions and namespaces in declaration order.
    #[inline]
    pub fn tools(&self) -> &[ToolDeclaration] {
        &self.tools
    }

    /// Returns the reasoning effort of this conversation, where [`None`] selects the renderer's default.
    #[inline]
    pub fn reasoning_effort(&self) -> Option<&ReasoningEffort> {
        self.reasoning_effort.as_ref()
    }

    /// Checks the parts allowed for each role, the placement of an incomplete assistant message and the JSON values
    /// of declared return schemas. Each renderer checks its own format and vocabulary separately. Use
    /// [`Self::validate_tool_history`] to check call references.
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::InvalidConversation`] for the first invalid message or a return schema containing
    /// duplicate keys, non-finite numbers or nesting beyond the limit of [`JsonValue::parse`].
    pub fn validate(&self) -> Result<(), RendererError> {
        let messages = self.messages();
        for (index, message) in messages.iter().enumerate() {
            let role = message.role();
            for part in message.parts() {
                let (kind, is_valid) = match part {
                    MessagePart::Content(_) => ("content outside a tool result", role != Role::Tool),
                    MessagePart::Commentary(_) => ("commentary", role == Role::Assistant),
                    MessagePart::Reasoning(_) => ("reasoning", role == Role::Assistant),
                    MessagePart::ToolCall(_) => ("tool calls", role == Role::Assistant),
                    MessagePart::ToolResult(_) => ("tool results", role == Role::Tool),
                };
                if !is_valid {
                    return Err(RendererError::InvalidConversation {
                        message: format!("the `{role}` message at index {index} cannot have {kind}"),
                    });
                }
            }

            if message.sampled_tokens().is_some() && role != Role::Assistant {
                return Err(RendererError::InvalidConversation {
                    message: format!("the `{role}` message at index {index} cannot have sampled tokens"),
                });
            }

            if role == Role::Tool {
                if message.parts().is_empty() {
                    return Err(RendererError::InvalidConversation {
                        message: format!("the `tool` message at index {index} must have tool results"),
                    });
                }

                // The formats would ignore the name, although it looks like the name of the function.
                if message.name().is_some() {
                    return Err(RendererError::InvalidConversation {
                        message: format!(
                            "the `tool` message at index {index} cannot have a name, because each tool result has its \
                            own",
                        ),
                    });
                }
            }

            if !message.is_complete()
                && (role != Role::Assistant
                    || index + 1 != messages.len()
                    || (message.parts().is_empty() && message.sampled_tokens().is_none()))
            {
                return Err(RendererError::InvalidConversation {
                    message: format!(
                        "the incomplete message at index {index} must be the last one, come from the assistant, and \
                        have parts or sampled tokens",
                    ),
                });
            }
        }

        for declaration in self.tools() {
            let tools = match declaration {
                ToolDeclaration::Function(tool) => from_ref(tool),
                ToolDeclaration::Namespace(namespace) => namespace.tools(),
            };
            for tool in tools {
                let Some(schema) = tool.return_schema() else { continue };
                let Err(JsonError::Invalid { message }) = schema.validate(0) else { continue };
                let name = match declaration {
                    ToolDeclaration::Function(_) => tool.name().to_string(),
                    ToolDeclaration::Namespace(namespace) => format!("{}.{}", namespace.name(), tool.name()),
                };
                return Err(RendererError::InvalidConversation {
                    message: format!("{message} in the return schema of `{name}`"),
                });
            }
        }

        Ok(())
    }

    /// Checks references between tool calls and results in a complete history. A call can still be waiting for a
    /// result, and results can arrive in any order. Calls and results without a non-empty identifier are skipped.
    ///
    /// Renderers also accept partial histories, so they leave this check to the caller. Use [`Self::validate`] to
    /// check message structure separately.
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::InvalidConversation`] if two calls share an identifier, a result refers to no earlier
    /// call or repeats a previous result, or its non-empty function name disagrees with the call.
    #[inline]
    pub fn validate_tool_history(&self) -> Result<(), RendererError> {
        self.check_tool_history(false)
    }

    /// Checks [`Self::validate_tool_history`] and verifies that identified results follow the order of their calls.
    /// Use this before rendering formats such as GLM 5.2 and Mistral 5 that omit the identifiers of results. The
    /// positions count all calls and results. The caller must check the placement of results without identifiers.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::validate_tool_history`] or [`RendererError::InvalidConversation`] if an identified
    /// result does not occupy the position of its call. Pending calls may follow all calls with results.
    #[inline]
    pub fn validate_tool_result_order(&self) -> Result<(), RendererError> {
        self.check_tool_history(true)
    }

    /// Checks each identified result against earlier calls, optionally comparing their positions as well.
    fn check_tool_history(&self, ordered: bool) -> Result<(), RendererError> {
        let mut calls = HashMap::new();
        let mut call_count = 0;
        let mut result_count = 0;
        for (index, message) in self.messages.iter().enumerate() {
            for (part, item) in message.parts().iter().enumerate() {
                match item {
                    MessagePart::ToolCall(call) => {
                        call_count += 1;
                        let Some(id) = call.id().filter(|id| !id.is_empty()) else { continue };
                        let entry = ((index, part), call.name(), call_count, None);
                        if let Some(((first, first_part), _, _, _)) = calls.insert(id, entry) {
                            return Err(RendererError::InvalidConversation {
                                message: format!(
                                    "tool calls at message {first} part {first_part} and message {index} part {part} \
                                    share the identifier `{id}`",
                                ),
                            });
                        }
                    }
                    MessagePart::ToolResult(result) => {
                        result_count += 1;
                        let Some(id) = result.call_id().filter(|id| !id.is_empty()) else { continue };
                        let Some((position, name, ordinal, resolved)) = calls.get_mut(id) else {
                            return Err(RendererError::InvalidConversation {
                                message: format!(
                                    "the tool result at message {index} part {part} refers to no earlier call `{id}`",
                                ),
                            });
                        };

                        if let Some((first, first_part)) = resolved.replace((index, part)) {
                            return Err(RendererError::InvalidConversation {
                                message: format!(
                                    "tool results at message {first} part {first_part} and message {index} part {part} \
                                    refer to the same call `{id}`",
                                ),
                            });
                        }

                        if let Some(supplied) = result.name().filter(|name| !name.is_empty())
                            && supplied != *name
                        {
                            return Err(RendererError::InvalidConversation {
                                message: format!(
                                    "the tool result at message {} part {} names `{}`, but call `{}` \
                                     at message {} part {} names `{}`",
                                    index, part, supplied, id, position.0, position.1, name,
                                ),
                            });
                        }

                        if ordered && *ordinal != result_count {
                            return Err(RendererError::InvalidConversation {
                                message: format!(
                                    "the tool result at message {} part {} is result {}, but call `{}` \
                                     at message {} part {} is call {}",
                                    index, part, result_count, id, position.0, position.1, ordinal,
                                ),
                            });
                        }
                    }
                    MessagePart::Content(_) | MessagePart::Commentary(_) | MessagePart::Reasoning(_) => {}
                }
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::iter::once;

    use pretty_assertions::assert_eq;

    use crate::renderers::json::JsonError;
    use crate::renderers::tests::object;

    use super::*;

    /// The caller starts a response with one supervised token and the template supplies the next block's opener.
    fn response_tokens() -> ResponseTokens {
        let base = RenderedConversation::new(vec![1], vec![false]).unwrap();
        let prompt = RenderedConversation::new(vec![1, 2, 3], vec![false, true, false]).unwrap();
        ResponseTokens::from_prompts(&base, &prompt, vec![4]).unwrap()
    }

    #[test]
    fn test_role_display() {
        assert_eq!(Role::System.to_string(), "system");
        assert_eq!(Role::Developer.to_string(), "developer");
        assert_eq!(Role::User.to_string(), "user");
        assert_eq!(Role::Assistant.to_string(), "assistant");
        assert_eq!(Role::Tool.to_string(), "tool");
    }

    #[test]
    fn test_video_frame_new() {
        assert_eq!(VideoFrame::new(9, 5), VideoFrame { timestamp: 9, token_count: 5 });
    }

    #[test]
    fn test_video_frame_timestamp() {
        assert_eq!(VideoFrame::new(9, 5).timestamp(), 9);
    }

    #[test]
    fn test_video_frame_token_count() {
        assert_eq!(VideoFrame::new(9, 5).token_count(), 5);
    }

    #[test]
    fn test_content_part_video() {
        assert_eq!(
            ContentPart::video(2, [0, 9, 9]),
            ContentPart::Video { frames: vec![VideoFrame::new(0, 2), VideoFrame::new(9, 2), VideoFrame::new(9, 2)] },
        );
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
    fn test_tool_call_from_json() {
        let source = r#" { "z": -0.0, "a": [1e2, "\u00e9"] } "#;
        let call = ToolCall::from_json("f", source).unwrap();
        assert_eq!(call.arguments_json(), Some(source));
        assert_eq!(call.arguments(), &JsonValue::parse(source).unwrap());

        // A template can distinguish two otherwise identical calls by their argument spelling.
        let structured = ToolCall::new("f", call.arguments().clone()).unwrap();
        assert_ne!(call, structured);
        for value in ["null", "false", "0", r#""{}""#, "[]"] {
            assert!(matches!(
                ToolCall::from_json("f", value),
                Err(RendererError::InvalidConversation { message })
                    if message == "the arguments of the tool call of `f` must be a JSON object",
            ));
        }

        let invalid = [
            (r#"{"x":[{"a":1,"\u0061":2}]}"#, "duplicate object key at byte 13"),
            ("{} {}", "unexpected character at byte 3"),
            (r#"{"x":1e999}"#, "the number at byte 5 is not finite"),
            (r#"{"x":"\q"}"#, "invalid escape sequence at byte 7"),
        ];
        for (source, expected) in invalid {
            assert_eq!(
                ToolCall::from_json("f", source),
                Err(RendererError::Json(JsonError::Invalid { message: expected.to_string() })),
            );
        }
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
    fn test_tool_call_arguments_json() {
        assert_eq!(ToolCall::new("f", object(vec![])).unwrap().arguments_json(), None);
        assert_eq!(ToolCall::from_json("f", " {}\n").unwrap().with_id("a").arguments_json(), Some(" {}\n"));
    }

    #[test]
    fn test_tool_output_from() {
        let content = vec![ContentPart::Text("Hi".to_string())];
        assert_eq!(ToolOutput::from("Hi"), ToolOutput::Content(content.clone()));
        assert_eq!(ToolOutput::from("Hi".to_string()), ToolOutput::Content(content.clone()));
        assert_eq!(ToolOutput::from(content.clone()), ToolOutput::Content(content));

        // A JSON string is not the same as text, because formats can quote it.
        let value = JsonValue::String("Hi".to_string());
        assert_eq!(ToolOutput::from(value.clone()), ToolOutput::Json(value));
    }

    #[test]
    fn test_tool_result_new() {
        let result = ToolResult::new("Sunny");
        assert_eq!(result.call_id(), None);
        assert_eq!(result.name(), None);
        assert_eq!(result.output(), &ToolOutput::from("Sunny"));
        assert!(!result.is_error());
    }

    #[test]
    fn test_tool_result_with_call_id() {
        assert_eq!(ToolResult::new("A").with_call_id("call_1").with_call_id("call_2").call_id(), Some("call_2"));
    }

    #[test]
    fn test_tool_result_with_name() {
        assert_eq!(ToolResult::new("A").with_name("f").with_name("search").name(), Some("search"));
    }

    #[test]
    fn test_tool_result_with_is_error() {
        assert!(ToolResult::new("A").with_is_error(true).is_error());
    }

    #[test]
    fn test_tool_result_call_id() {
        assert_eq!(ToolResult::new("A").call_id(), None);
        assert_eq!(ToolResult::new("A").with_call_id("call_1").call_id(), Some("call_1"));
    }

    #[test]
    fn test_tool_result_name() {
        assert_eq!(ToolResult::new("A").name(), None);
        assert_eq!(ToolResult::new("A").with_name("search").name(), Some("search"));
    }

    #[test]
    fn test_tool_result_output() {
        let content = vec![ContentPart::Image { token_count: 4 }];
        assert_eq!(ToolResult::new(content.clone()).output(), &ToolOutput::Content(content));
        assert_eq!(ToolResult::new(JsonValue::Null).output(), &ToolOutput::Json(JsonValue::Null));
    }

    #[test]
    fn test_tool_result_is_error() {
        assert!(!ToolResult::new("A").is_error());
        assert!(!ToolResult::new("A").with_is_error(true).with_is_error(false).is_error());
    }

    #[test]
    fn test_tool_new() {
        let tool = Tool::new("search");
        assert_eq!(tool.description(), "");
        assert_eq!(tool.parameters(), &JsonValue::Object(Vec::new()));
        assert_eq!(tool.return_schema(), None);
        assert_eq!(tool.defer_loading(), None);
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
    fn test_tool_with_return_schema() {
        let schema = JsonValue::parse(r#"{"type":"array","items":{"type":"string"}}"#).unwrap();
        let tool = Tool::new("search").with_return_schema(JsonValue::Null).with_return_schema(schema.clone());
        assert_eq!(tool.return_schema(), Some(&schema));
        assert_eq!(tool.parameters(), &object(Vec::new()));
    }

    #[test]
    fn test_tool_with_defer_loading() {
        let tool = Tool::new("search").with_defer_loading(true).with_defer_loading(false);
        assert_eq!(tool.defer_loading(), Some(false));
        assert_ne!(tool, Tool::new("search"));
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
    fn test_tool_return_schema() {
        let schema = object(Vec::new());
        assert_eq!(Tool::new("f").with_return_schema(schema.clone()).return_schema(), Some(&schema));
    }

    #[test]
    fn test_tool_defer_loading() {
        assert_eq!(Tool::new("f").with_defer_loading(true).defer_loading(), Some(true));
    }

    #[test]
    fn test_tool_type() {
        assert_eq!(Tool::new("f").with_type("computer").r#type(), "computer");
    }

    #[test]
    fn test_tool_namespace_new() {
        let namespace = ToolNamespace::new("files");
        assert_eq!(namespace.description(), "");
        assert!(namespace.tools().is_empty());
        assert!(!namespace.defer_loading());
    }

    #[test]
    fn test_tool_namespace_with_description() {
        let namespace = ToolNamespace::new("files").with_description("Old").with_description("File operations.");
        assert_eq!(namespace.description(), "File operations.");
    }

    #[test]
    fn test_tool_namespace_with_tool() {
        let namespace = ToolNamespace::new("files").with_tool(Tool::new("read")).with_tool(Tool::new("write"));
        assert_eq!(namespace.tools(), &[Tool::new("read"), Tool::new("write")]);
    }

    #[test]
    fn test_tool_namespace_with_defer_loading() {
        let namespace = ToolNamespace::new("files")
            .with_tool(Tool::new("read"))
            .with_tool(Tool::new("write").with_defer_loading(false))
            .with_defer_loading(true);
        assert_eq!(namespace.tools()[0].defer_loading(), None);
        assert_eq!(namespace.tools()[1].defer_loading(), Some(false));
    }

    #[test]
    fn test_tool_namespace_name() {
        assert_eq!(ToolNamespace::new("files").name(), "files");
    }

    #[test]
    fn test_tool_namespace_description() {
        assert_eq!(ToolNamespace::new("files").with_description("Files").description(), "Files");
    }

    #[test]
    fn test_tool_namespace_tools() {
        let tool = Tool::new("read").with_description("Read one file.");
        assert_eq!(ToolNamespace::new("files").with_tool(tool.clone()).tools(), from_ref(&tool));
    }

    #[test]
    fn test_tool_namespace_defer_loading() {
        assert!(ToolNamespace::new("files").with_defer_loading(true).defer_loading());
    }

    #[test]
    fn test_tool_declaration_function() {
        let tool = Tool::new("files").with_type("namespace");
        assert_eq!(ToolDeclaration::from(tool.clone()).function("Test"), Ok(&tool));
        assert_eq!(
            ToolDeclaration::from(ToolNamespace::new("files")).function("Test"),
            Err(unsupported("Test", "tool namespaces")),
        );
    }

    #[test]
    fn test_response_tokens_new() {
        let response_tokens = ResponseTokens::new(vec![1, 2]);
        assert!(response_tokens.prefix_tokens().is_empty());
        assert_eq!(response_tokens.sampled_tokens(), response_tokens.tokens());
        assert!(response_tokens.supervision().eq([true, true]));
    }

    #[test]
    fn test_response_tokens_from_prompts() {
        let base = RenderedConversation::new(vec![1, 2], vec![false, true])
            .unwrap()
            .with_image_spans(once(0..1).collect())
            .unwrap()
            .with_sampled_spans(once(1..2).collect())
            .unwrap();
        assert_eq!(ResponseTokens::from_prompts(&base, &base, vec![4]), Ok(ResponseTokens::new(vec![4])));

        // The response starts after the original prompt and includes the authored prefix and the new sample.
        let prompt = RenderedConversation::new(vec![1, 2, 3], vec![false, true, true])
            .unwrap()
            .with_image_spans(once(0..1).collect())
            .unwrap()
            .with_sampled_spans(once(1..2).collect())
            .unwrap();
        let response_tokens = ResponseTokens::from_prompts(&base, &prompt, vec![4]).unwrap();
        assert_eq!(response_tokens.tokens(), &[3, 4]);
        assert_eq!(response_tokens.sampled_tokens(), &[4]);
    }

    #[test]
    fn test_response_tokens_from_prompts_errors() {
        let base = RenderedConversation::new(vec![1], vec![false]).unwrap();
        for prompt in [
            RenderedConversation::default(),
            RenderedConversation::new(vec![2], vec![false]).unwrap(),
            RenderedConversation::new(vec![1], vec![true]).unwrap(),
        ] {
            assert!(matches!(
                ResponseTokens::from_prompts(&base, &prompt, vec![3]),
                Err(RendererError::InvalidRenderedConversation { message })
                    if message == "the continued prompt must start with the original tokens and supervision",
            ));
        }

        let prompt = RenderedConversation::new(vec![1, 2, 3], vec![false, false, true]).unwrap();
        for changed in [
            prompt.clone().with_image_spans(once(0..1).collect()).unwrap(),
            prompt.clone().with_audio_spans(once(1..2).collect()).unwrap(),
            prompt.clone().with_video_spans(once(1..2).collect()).unwrap(),
            prompt.clone().with_sampled_spans(once(2..3).collect()).unwrap(),
        ] {
            assert!(matches!(
                ResponseTokens::from_prompts(&base, &changed, vec![4]),
                Err(RendererError::InvalidRenderedConversation { message })
                    if message == "the continued prompt must preserve exactly the original media and sampled spans",
            ));
        }

        // Identical feature spans can represent two images or two rows of the same image.
        let images = RenderedConversation::new(vec![1, 2, 1], vec![false; 3]).unwrap();
        let separate = images.clone().with_image_spans(vec![0..1, 2..3]).unwrap();
        let grouped = images.with_image_groups(vec![vec![0..1, 2..3]]).unwrap();
        assert!(matches!(
            ResponseTokens::from_prompts(&separate, &grouped, vec![4]),
            Err(RendererError::InvalidRenderedConversation { message })
                if message == "the continued prompt must preserve exactly the original media and sampled spans",
        ));

        assert!(matches!(
            ResponseTokens::from_prompts(&base, &prompt, Vec::new()),
            Err(RendererError::InvalidRenderedConversation { message })
                if message == "the response tokens must include at least one sampled token",
        ));
    }

    #[test]
    fn test_response_tokens_tokens() {
        assert_eq!(response_tokens().tokens(), &[2, 3, 4]);
    }

    #[test]
    fn test_response_tokens_prefix_tokens() {
        assert_eq!(response_tokens().prefix_tokens(), &[2, 3]);
    }

    #[test]
    fn test_response_tokens_sampled_tokens() {
        assert_eq!(response_tokens().sampled_tokens(), &[4]);
    }

    #[test]
    fn test_response_tokens_supervision() {
        assert!(response_tokens().supervision().eq([true, false, true]));
    }

    #[test]
    fn test_response_tokens_append_sampled_tokens() {
        let mut response_tokens = response_tokens();
        response_tokens.append_sampled_tokens(&[5, 6]);
        response_tokens.append_sampled_tokens(&[7]);
        assert_eq!(response_tokens.tokens(), &[2, 3, 4, 5, 6, 7]);
        assert_eq!(response_tokens.prefix_tokens(), &[2, 3]);
        assert_eq!(response_tokens.sampled_tokens(), &[4, 5, 6, 7]);
        assert!(response_tokens.supervision().eq([true, false, true, true, true, true]));
    }

    #[test]
    fn test_message_new() {
        let message = Message::new(Role::User);
        assert_eq!(message.name(), None);
        assert_eq!(message.parts(), &[]);
        assert!(message.is_complete());
        assert_eq!(message.sampled_tokens(), None);
    }

    #[test]
    fn test_message_text() {
        let message = Message::text(Role::Assistant, "Hello!");
        assert_eq!(message.role(), Role::Assistant);
        assert_eq!(message.parts(), &[MessagePart::Content(ContentPart::Text("Hello!".to_string()))]);
    }

    #[test]
    fn test_message_from_parsed_parts() {
        // A lone text is a scalar even when empty. Alongside reasoning only a non-empty text is a scalar.
        for message in [
            Message::new(Role::Assistant),
            Message::text(Role::Assistant, ""),
            Message::new(Role::Assistant)
                .with_reasoning("Hm")
                .with_content_part(ContentPart::Text(String::new())),
            Message::new(Role::Assistant).with_reasoning("Hm").with_text("A").with_is_complete(false),
            Message::text(Role::Assistant, "A").with_reasoning("Hm").with_text("B"),
        ] {
            assert_eq!(Message::from_parsed_parts(message.parts().to_vec(), message.is_complete()), message);
        }
    }

    #[test]
    fn test_message_with_name() {
        let message = Message::new(Role::Assistant).with_name("helper").with_name("critic");
        assert_eq!(message.name(), Some("critic"));
    }

    #[test]
    fn test_message_with_text() {
        let message = Message::new(Role::Assistant).with_text("A").with_reasoning("Hm").with_text("B");
        let expected_parts = [
            MessagePart::Content(ContentPart::Text("A".to_string())),
            MessagePart::Reasoning("Hm".to_string()),
            MessagePart::Content(ContentPart::Text("B".to_string())),
        ];
        assert_eq!(message.parts(), &expected_parts);
    }

    #[test]
    fn test_message_with_content_part() {
        let message = Message::text(Role::User, "Look.").with_content_part(ContentPart::Image { token_count: 4 });
        let expected_parts = [
            MessagePart::Content(ContentPart::Text("Look.".to_string())),
            MessagePart::Content(ContentPart::Image { token_count: 4 }),
        ];
        assert_eq!(message.parts(), &expected_parts);
    }

    #[test]
    fn test_message_with_commentary() {
        let message = Message::new(Role::Assistant).with_commentary("Searching.");
        assert_eq!(message.parts(), &[MessagePart::Commentary("Searching.".to_string())]);
    }

    #[test]
    fn test_message_with_reasoning() {
        let message = Message::new(Role::Assistant).with_reasoning("First").with_reasoning("Second");
        let expected_parts =
            [MessagePart::Reasoning("First".to_string()), MessagePart::Reasoning("Second".to_string())];
        assert_eq!(message.parts(), &expected_parts);
    }

    #[test]
    fn test_message_with_tool_call() {
        let tool_call = ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap();
        let message = Message::new(Role::Assistant).with_tool_call(tool_call.clone());
        assert_eq!(message.parts(), &[MessagePart::ToolCall(tool_call)]);
    }

    #[test]
    fn test_message_with_tool_result() {
        let message = Message::new(Role::Tool).with_tool_result(ToolResult::new("Sunny"));
        assert_eq!(message.parts(), &[MessagePart::ToolResult(ToolResult::new("Sunny"))]);
    }

    #[test]
    fn test_message_with_is_complete() {
        let message = Message::text(Role::Assistant, "The answer is").with_is_complete(false);
        assert!(!message.is_complete());
        assert!(message.with_is_complete(true).is_complete());
    }

    #[test]
    fn test_message_with_sampled_tokens() {
        // Sampled tokens leave the parts as the caller set them.
        let message = Message::text(Role::Assistant, "Hi").with_sampled_tokens(vec![72, 105, 256]);
        assert_eq!(message.sampled_tokens(), Some([72, 105, 256].as_slice()));
        assert_eq!(message.parts(), &[MessagePart::Content(ContentPart::Text("Hi".to_string()))]);
    }

    #[test]
    fn test_message_with_response_tokens() {
        let message = Message::new(Role::Assistant).with_is_complete(false).with_response_tokens(response_tokens());
        assert!(!message.is_complete());
        assert_eq!(message.sampled_tokens(), Some([4].as_slice()));
        assert_eq!(message.with_sampled_tokens(vec![5]).response_tokens(), Some(&ResponseTokens::new(vec![5])));
    }

    #[test]
    fn test_message_without_response_tokens() {
        let message = Message::text(Role::Assistant, "Hi").with_response_tokens(response_tokens()).with_text("!");
        assert!(message.response_tokens().is_some());
        assert_eq!(message.without_response_tokens(), Message::text(Role::Assistant, "Hi").with_text("!"));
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
    fn test_message_parts() {
        let message = Message::new(Role::Assistant).with_commentary("A").with_text("B").with_reasoning("C");
        let expected_parts = [
            MessagePart::Commentary("A".to_string()),
            MessagePart::Content(ContentPart::Text("B".to_string())),
            MessagePart::Reasoning("C".to_string()),
        ];
        assert_eq!(message.parts(), &expected_parts);
    }

    #[test]
    fn test_message_content() {
        let message = Message::new(Role::Assistant).with_text("A").with_commentary("B").with_text("C");
        let expected_content = [ContentPart::Text("A".to_string()), ContentPart::Text("C".to_string())];
        assert_eq!(message.content().cloned().collect::<Vec<_>>(), expected_content);
    }

    #[test]
    fn test_message_string_content() {
        // Templates can give a single text part different spacing from a scalar with the same text.
        let scalar = Message::text(Role::System, "Hi");
        let list = Message::new(Role::System).with_content_part(ContentPart::Text("Hi".to_string()));
        assert_eq!(scalar.parts(), list.parts());
        assert_eq!(scalar.string_content(), Some("Hi"));
        assert_eq!(list.string_content(), None);
        assert_eq!(scalar.clone().with_content_part(ContentPart::Text("!".to_string())).string_content(), None);
        assert_eq!(scalar.with_text("!").string_content(), None);
        assert_eq!(list.with_text("!").string_content(), None);
        assert_eq!(Message::new(Role::Assistant).with_reasoning("Hm").with_text("").string_content(), Some(""));
    }

    #[test]
    fn test_message_commentary() {
        let message = Message::new(Role::Assistant).with_commentary("A").with_reasoning("B").with_commentary("C");
        assert_eq!(message.commentary().collect::<Vec<_>>(), ["A", "C"]);
    }

    #[test]
    fn test_message_reasoning() {
        let message = Message::new(Role::Assistant).with_reasoning("A").with_text("B").with_reasoning("");
        assert_eq!(message.reasoning().collect::<Vec<_>>(), ["A", ""]);
    }

    #[test]
    fn test_message_tool_calls() {
        let first = ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap();
        let second = ToolCall::new("g", JsonValue::Object(Vec::new())).unwrap();
        let message = Message::new(Role::Assistant)
            .with_tool_call(first.clone())
            .with_text("A")
            .with_tool_call(second.clone());
        assert_eq!(message.tool_calls().collect::<Vec<_>>(), [&first, &second]);
    }

    #[test]
    fn test_message_tool_results() {
        let message = Message::new(Role::Tool)
            .with_tool_result(ToolResult::new("A"))
            .with_tool_result(ToolResult::new("B"));
        assert_eq!(message.tool_results().collect::<Vec<_>>(), [&ToolResult::new("A"), &ToolResult::new("B")]);
    }

    #[test]
    fn test_message_is_complete() {
        // Sampled tokens do not determine whether the model continues the message.
        let message = Message::new(Role::Assistant).with_sampled_tokens(vec![72]);
        assert!(message.is_complete());
        assert!(!message.with_is_complete(false).is_complete());
    }

    #[test]
    fn test_message_sampled_tokens() {
        let message = Message::new(Role::Assistant).with_sampled_tokens(Vec::new());
        assert_eq!(message.sampled_tokens(), Some([].as_slice()));
    }

    #[test]
    fn test_message_response_tokens() {
        let message = Message::new(Role::Assistant);
        assert_eq!(message.response_tokens(), None);
        let response_tokens = response_tokens();
        assert_eq!(message.with_response_tokens(response_tokens.clone()).response_tokens(), Some(&response_tokens));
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
        let files = ToolNamespace::new("files").with_tool(Tool::new("read"));
        let conversation = Conversation::default().with_tool(Tool::new("f")).with_tool(files.clone());
        assert_eq!(
            conversation.tools(),
            &[ToolDeclaration::Function(Tool::new("f")), ToolDeclaration::Namespace(files)],
        );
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
    fn test_conversation_validate() {
        let tool_call = ToolCall::new("f", JsonValue::Object(Vec::new())).unwrap();
        let messages = vec![
            Message::new(Role::System),
            Message::new(Role::Developer),
            Message::text(Role::User, "Hi"),
            Message::new(Role::Assistant)
                .with_text("A")
                .with_commentary("B")
                .with_reasoning("C")
                .with_tool_call(tool_call.clone()),
            Message::new(Role::Tool).with_tool_result(ToolResult::new("D")),
        ];
        let conversation = Conversation::new(messages);
        assert_eq!(conversation.validate(), Ok(()));

        // Rendering the tokens is what rejects empty ones.
        let conversation = conversation.with_message(Message::new(Role::Assistant).with_sampled_tokens(Vec::new()));
        assert_eq!(conversation.validate(), Ok(()));

        let result = ToolResult::new("A");
        let cases = [
            (Message::text(Role::Tool, "A"), "the `tool` message at index 1 cannot have content outside a tool result"),
            (Message::new(Role::System).with_commentary("A"), "the `system` message at index 1 cannot have commentary"),
            (
                Message::new(Role::Developer).with_reasoning("A"),
                "the `developer` message at index 1 cannot have reasoning",
            ),
            (Message::new(Role::User).with_reasoning("A"), "the `user` message at index 1 cannot have reasoning"),
            (
                Message::new(Role::Tool).with_tool_call(tool_call),
                "the `tool` message at index 1 cannot have tool calls",
            ),
            (
                Message::new(Role::Assistant).with_tool_result(result.clone()),
                "the `assistant` message at index 1 cannot have tool results",
            ),
            (
                Message::new(Role::User).with_sampled_tokens(vec![1]),
                "the `user` message at index 1 cannot have sampled tokens",
            ),
            (Message::new(Role::Tool), "the `tool` message at index 1 must have tool results"),
            (
                Message::new(Role::Tool).with_name("f").with_tool_result(result),
                "the `tool` message at index 1 cannot have a name, because each tool result has its own",
            ),
        ];
        for (message, expected) in cases {
            assert!(matches!(
                Conversation::new(vec![Message::text(Role::User, "Hi"), message]).validate(),
                Err(RendererError::InvalidConversation { message }) if message == expected,
            ));
        }
    }

    #[test]
    fn test_conversation_validate_incomplete() {
        let user = Message::text(Role::User, "Hi");
        let incomplete = Message::text(Role::Assistant, "A").with_is_complete(false);
        assert_eq!(Conversation::new(vec![user.clone(), incomplete.clone()]).validate(), Ok(()));
        let sampled = Message::new(Role::Assistant).with_sampled_tokens(vec![1]).with_is_complete(false);
        assert_eq!(Conversation::new(vec![user.clone(), sampled]).validate(), Ok(()));

        let cases = [
            (vec![user.clone(), user.clone().with_is_complete(false)], 1),
            (vec![incomplete.clone(), user.clone()], 0),
            (vec![user, Message::new(Role::Assistant).with_is_complete(false)], 1),
        ];
        for (messages, index) in cases {
            let expected = format!(
                "the incomplete message at index {index} must be the last one, come from the assistant, and have parts \
                or sampled tokens",
            );
            assert!(matches!(
                Conversation::new(messages).validate(),
                Err(RendererError::InvalidConversation { message }) if message == expected,
            ));
        }
    }

    #[test]
    fn test_conversation_validate_return_schemas() {
        let schema = JsonValue::parse(r#"{"type":"object","properties":{"x":{"type":"null"}}}"#).unwrap();
        let conversation = Conversation::default().with_tool(Tool::new("f").with_return_schema(schema));
        assert_eq!(conversation.validate(), Ok(()));

        let repeated = object(vec![("x", JsonValue::Null), ("x", JsonValue::Boolean(true))]);
        let tool = Tool::new("g").with_return_schema(object(vec![("properties", repeated)]));
        assert_eq!(
            conversation.clone().with_tool(tool).validate(),
            Err(RendererError::InvalidConversation {
                message: "duplicate key `x` in the return schema of `g`".to_string(),
            }),
        );

        // A renderer that reads the declarations back from the prompt must be able to parse the entire schema.
        let schema = (0..129).fold(JsonValue::Null, |value, _| JsonValue::Array(vec![value]));
        let tool = Tool::new("nested").with_return_schema(schema);
        assert_eq!(
            conversation.clone().with_tool(tool).validate(),
            Err(RendererError::InvalidConversation {
                message: "nesting exceeds 128 levels in the return schema of `nested`".to_string(),
            }),
        );

        // A deferred declaration still has to be valid JSON, even when the template only emits its name.
        let values = JsonValue::Array(vec![JsonValue::Float(f64::INFINITY)]);
        let tool = Tool::new("read").with_return_schema(object(vec![("enum", values)]));
        let files = ToolNamespace::new("files").with_tool(tool).with_defer_loading(true);
        assert_eq!(
            conversation.with_tool(files).validate(),
            Err(RendererError::InvalidConversation {
                message: "non-finite number in the return schema of `files.read`".to_string(),
            }),
        );
    }

    #[test]
    fn test_conversation_validate_tool_history() {
        let call = ToolCall::new("f", object(Vec::new())).unwrap().with_id("a");
        let assistant = Message::new(Role::Assistant).with_tool_call(call.clone());
        let result = ToolResult::new("A").with_call_id("a").with_name("f");
        let tool = Message::new(Role::Tool).with_tool_result(result.clone());

        // An undeclared call can still be waiting for a result. An unidentified result cannot resolve it.
        let pending = Conversation::new(vec![assistant.clone()]);
        assert_eq!(pending.validate_tool_history(), Ok(()));
        let unidentified = Message::new(Role::Tool).with_tool_result(ToolResult::new("B").with_name("g"));
        let history = pending.clone().with_message(unidentified).with_message(tool.clone());
        assert_eq!(history.validate_tool_history(), Ok(()));

        // Structural validation accepts partial histories. The optional check requires an earlier call.
        let forward = Conversation::new(vec![tool.clone(), assistant.clone()]);
        assert_eq!(forward.validate(), Ok(()));
        assert!(matches!(
            forward.validate_tool_history(),
            Err(RendererError::InvalidConversation { message })
                if message == "the tool result at message 0 part 0 refers to no earlier call `a`",
        ));
        let duplicate = Conversation::new(vec![assistant.with_tool_call(call)]);
        assert!(matches!(
            duplicate.validate_tool_history(),
            Err(RendererError::InvalidConversation { message })
                if message == "tool calls at message 0 part 0 and message 0 part 1 share the identifier `a`",
        ));
        assert!(matches!(
            history.with_message(tool).validate_tool_history(),
            Err(RendererError::InvalidConversation { message })
                if message == "tool results at message 2 part 0 and message 3 part 0 refer to the same call `a`",
        ));
        let wrong_name = Message::new(Role::Tool).with_tool_result(result.with_name("g"));
        assert!(matches!(
            pending.with_message(wrong_name).validate_tool_history(),
            Err(RendererError::InvalidConversation { message })
                if message == "the tool result at message 1 part 0 names `g`, but call `a` at message 0 part 0 \
                    names `f`",
        ));
    }

    #[test]
    fn test_conversation_validate_tool_result_order() {
        let call = ToolCall::new("f", object(Vec::new())).unwrap();
        let assistant = Message::new(Role::Assistant)
            .with_tool_call(call.clone().with_id("a"))
            .with_tool_call(call.with_id("b"));
        let first = ToolResult::new("A").with_call_id("a");
        let second = ToolResult::new("B").with_call_id("b");
        let tool = Message::new(Role::Tool).with_tool_result(first.clone()).with_tool_result(second.clone());
        let history = Conversation::new(vec![assistant]);
        assert_eq!(history.clone().with_message(tool).validate_tool_result_order(), Ok(()));

        // Returning only the second result would make it appear to answer the first call.
        let in_order = history.clone().with_message(Message::new(Role::Tool).with_tool_result(first.clone()));
        assert_eq!(in_order.validate_tool_result_order(), Ok(()));
        let reversed = history.with_message(Message::new(Role::Tool).with_tool_result(second));
        assert_eq!(reversed.validate_tool_history(), Ok(()));
        let error = RendererError::InvalidConversation {
            message: "the tool result at message 1 part 0 is result 1, but call `b` at message 0 part 1 is call 2"
                .to_string(),
        };
        assert_eq!(reversed.validate_tool_result_order(), Err(error.clone()));

        let reversed = reversed.with_message(Message::new(Role::Tool).with_tool_result(first));
        assert_eq!(reversed.validate_tool_history(), Ok(()));
        assert_eq!(reversed.validate_tool_result_order(), Err(error));
    }
}
