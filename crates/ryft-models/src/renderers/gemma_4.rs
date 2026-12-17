//! Conversation templates for instruction-tuned Gemma 4. Base checkpoints consume plain prompts.

use crate::renderers::{
    ContentPart, Conversation, Media, Message, ReasoningEffort, RenderedConversation, Renderer, RendererError,
    Rendering, Role, Tool, ToolCall, special_token,
};
use crate::{Gemma4Variant, JsonValue, TokenId, Tokenizer};

/// Renders Gemma 4 conversations, including tool declarations, calls and responses. Use [`Renderer::render`] for
/// completed turns and [`Renderer::render_prompt`] for the context immediately before sampling. The latter supplies
/// the model header except when resuming a tool interaction. [`Gemma4Variant::E2B`] and [`Gemma4Variant::E4B`] omit
/// the empty thought channel that the larger models append to the header when thinking is disabled.
///
/// The default is disabled. Set [`ReasoningEffort::Named`] to `enabled` to insert the thinking instruction or `none`
/// to disable it. The template retains separate reasoning only for tool calls after the last user message. Use
/// the original generated tokens for replay, since rendering history removes earlier reasoning.
///
/// The supervision mask marks model output, including the stop token. Turn headers, observations, media features
/// and newlines after completed turns are context. A video occupies one timestamped span per sampled frame.
/// Audio is supported on E2B, E4B and Unified 12B. Supply counts from the corresponding processor before rendering.
///
/// Tool declarations use typed parameter schemas. Tool results use text content in a [`Role::Tool`] message after
/// the corresponding assistant call. For parallel calls, identify each result with [`Message::with_tool_call_id`]
/// matching a unique [`ToolCall::with_id`]. The literal string delimiter `<|"|>` cannot be escaped in a tool payload.
///
/// [`Renderer::parse`] recognizes the thought channel, calls with Gemma's unquoted argument keys and plain text.
/// Use one complete response per call. A stop may be present at the end. An incomplete channel or call is an error.
#[derive(Clone, Debug)]
pub struct Gemma4Renderer<T: Tokenizer> {
    /// Tokenizer for the instruction-tuned checkpoint.
    tokenizer: T,

    /// Template and modality selection.
    variant: Gemma4Variant,

    /// Start of sequence.
    start: TokenId,

    /// End of sequence, end of turn and start of tool response, in generation configuration order.
    stops: [TokenId; 3],

    /// Start of turn.
    turn: TokenId,

    /// Thinking instruction.
    think: TokenId,

    /// Thought channel delimiters.
    channel: [TokenId; 2],

    /// Tool declaration delimiters.
    tool: [TokenId; 2],

    /// Tool call delimiters.
    call: [TokenId; 2],

    /// End of tool response.
    response_end: TokenId,

    /// Delimiter of string arguments.
    quote: TokenId,

    /// Opening delimiter, placeholder and closing delimiter of an image.
    image: [TokenId; 3],

    /// Placeholder inside the image delimiters of a video frame.
    video: TokenId,

    /// Opening delimiter, placeholder and closing delimiter of an audio clip.
    audio: [TokenId; 3],
}

impl<T: Tokenizer> Gemma4Renderer<T> {
    /// Validates the control tokens of `tokenizer` for the instruction-tuned release of `variant`.
    pub fn new(tokenizer: T, variant: Gemma4Variant) -> Result<Self, RendererError> {
        Ok(Self {
            variant,
            start: special_token(&tokenizer, "<bos>")?,
            stops: [
                special_token(&tokenizer, "<eos>")?,
                special_token(&tokenizer, "<turn|>")?,
                special_token(&tokenizer, "<|tool_response>")?,
            ],
            turn: special_token(&tokenizer, "<|turn>")?,
            think: special_token(&tokenizer, "<|think|>")?,
            channel: [special_token(&tokenizer, "<|channel>")?, special_token(&tokenizer, "<channel|>")?],
            tool: [special_token(&tokenizer, "<|tool>")?, special_token(&tokenizer, "<tool|>")?],
            call: [special_token(&tokenizer, "<|tool_call>")?, special_token(&tokenizer, "<tool_call|>")?],
            response_end: special_token(&tokenizer, "<tool_response|>")?,
            quote: special_token(&tokenizer, QUOTE)?,
            image: [
                special_token(&tokenizer, "<|image>")?,
                special_token(&tokenizer, "<|image|>")?,
                special_token(&tokenizer, "<image|>")?,
            ],
            video: special_token(&tokenizer, "<|video|>")?,
            audio: [
                special_token(&tokenizer, "<|audio>")?,
                special_token(&tokenizer, "<|audio|>")?,
                special_token(&tokenizer, "<audio|>")?,
            ],
            tokenizer,
        })
    }

    /// Returns the tokenizer used for prompt fragments and sampled text.
    pub fn tokenizer(&self) -> &T {
        &self.tokenizer
    }

    /// Builds the common turn history and optionally appends the generation prefix.
    fn render_turns(&self, conversation: &Conversation, prompt: bool) -> Result<RenderedConversation, RendererError> {
        let thinking = match conversation.reasoning_effort() {
            None => false,
            Some(ReasoningEffort::Named(name)) if name == "none" => false,
            Some(ReasoningEffort::Named(name)) if name == "enabled" => true,
            Some(ReasoningEffort::Named(_) | ReasoningEffort::Value(_)) => {
                return Err(RendererError::InvalidConversation {
                    message: "Gemma 4 reasoning effort must be `none` or `enabled`".to_string(),
                });
            }
        };
        let compact = matches!(self.variant, Gemma4Variant::E2B | Gemma4Variant::E4B);
        let mut output = Rendering::new(if compact { 131_072 } else { 262_144 });
        output.push_tokens(&[self.start]);

        let mut messages = conversation.messages();
        let system = messages.first().filter(|message| message.role() == Role::System);
        if thinking || system.is_some() || !conversation.tools().is_empty() {
            output.push_tokens(&[self.turn]);
            output.push_text(&self.tokenizer, "system\n")?;
            if thinking {
                output.push_tokens(&[self.think]);
                output.push_text(&self.tokenizer, "\n")?;
            }

            if let Some(system) = system {
                messages = &messages[1..];
                self.render_content(&mut output, system)?;
            }
            for tool in conversation.tools() {
                output.push_tokens(&[self.tool[0]]);
                self.render_payload(&mut output, &declaration(tool)?)?;
                output.push_tokens(&[self.tool[1]]);
            }
            output.push_tokens(&[self.stops[1]]);
            output.push_text(&self.tokenizer, "\n")?;
        }

        // A tool call, its results and the model continuation share a single turn header.
        let last_user = messages.iter().rposition(|message| message.role() == Role::User);
        let mut previous_assistant = false;
        let mut awaiting_tool = false;
        let mut index = 0;
        while let Some(message) = messages.get(index) {
            let assistant = match message.role() {
                Role::User => false,
                Role::Assistant => true,
                Role::System | Role::Tool => {
                    return Err(RendererError::InvalidConversation {
                        message: format!("unexpected `{}` turn at message {index}", message.role()),
                    });
                }
            };
            if !(assistant && previous_assistant) {
                output.push_tokens(&[self.turn]);
                output.push_text(&self.tokenizer, if assistant { "model\n" } else { "user\n" })?;
            }
            previous_assistant = assistant;
            output.set_supervised(assistant);

            let calls = message.tool_calls();
            if !calls.is_empty()
                && last_user.is_none_or(|last| index > last)
                && let Some(reasoning) = message.reasoning().filter(|text| !text.is_empty())
            {
                output.push_tokens(&[self.channel[0]]);
                output.push_text(&self.tokenizer, &format!("thought\n{reasoning}\n"))?;
                output.push_tokens(&[self.channel[1]]);
            }
            for call in calls {
                validate_name(call.name())?;
                output.push_tokens(&[self.call[0]]);
                self.render_payload(
                    &mut output,
                    &format!("call:{}{}", call.name(), argument(call.arguments(), false)?),
                )?;
                output.push_tokens(&[self.call[1]]);
            }

            index += 1;
            awaiting_tool = !calls.is_empty();
            let mut responses = false;
            if awaiting_tool {
                while let Some(response) = messages.get(index).filter(|following| following.role() == Role::Tool) {
                    // Sampling ends at the first response marker. Later markers belong to the tool observations.
                    output.push_tokens(&[self.stops[2]]);
                    output.set_supervised(false);
                    self.render_response(&mut output, calls, response)?;
                    responses = true;
                    index += 1;
                }
            }

            output.set_supervised(assistant);
            self.render_content(&mut output, message)?;
            if awaiting_tool && !responses {
                output.push_tokens(&[self.stops[2]]);
            } else if !(responses && (message.content().is_empty() || message.empty_string)) {
                output.push_tokens(&[self.stops[1]]);
                output.set_supervised(false);
                output.push_text(&self.tokenizer, "\n")?;
            }
            output.set_supervised(false);
        }

        if prompt && !awaiting_tool {
            output.push_tokens(&[self.turn]);
            output.push_text(&self.tokenizer, "model\n")?;
            if !thinking && !compact {
                output.push_tokens(&[self.channel[0]]);
                output.push_text(&self.tokenizer, "thought\n")?;
                output.push_tokens(&[self.channel[1]]);
            }
        }

        output.finish()
    }

    /// Encodes adjacent text together so that merges can cross content part boundaries.
    fn render_content(&self, output: &mut Rendering, message: &Message) -> Result<(), RendererError> {
        if message.role() != Role::Assistant && (!message.tool_calls().is_empty() || message.reasoning().is_some()) {
            return Err(RendererError::InvalidConversation {
                message: "only assistant turns may contain calls or reasoning".to_string(),
            });
        }

        let mut text = String::new();
        for part in message.content() {
            match part {
                ContentPart::Text(value) => {
                    if message.role() == Role::Assistant {
                        // Remove embedded channels from earlier sampled messages just as the release template does.
                        let visible = value
                            .split("<channel|>")
                            .map(|part| part.split("<|channel>").next().unwrap())
                            .collect::<String>();
                        text.push_str(visible.trim());
                    } else {
                        text.push_str(value.trim());
                    }
                    continue;
                }
                _ if message.role() != Role::User => {
                    return Err(RendererError::InvalidConversation {
                        message: "Gemma 4 media require a user turn".to_string(),
                    });
                }
                ContentPart::Image { token_count } => {
                    output.push_text(&self.tokenizer, &text)?;
                    output.push_tokens(&[self.image[0]]);
                    output.push_media(Media::Image, self.image[1], *token_count)?;
                    output.push_tokens(&[self.image[2]]);
                }
                ContentPart::Audio { token_count } => {
                    if matches!(self.variant, Gemma4Variant::Dense31B | Gemma4Variant::Moe26BA4B) {
                        return Err(RendererError::InvalidConversation {
                            message: "Gemma 4 31B and 26B-A4B do not accept audio".to_string(),
                        });
                    }

                    output.push_text(&self.tokenizer, &text)?;
                    output.push_tokens(&[self.audio[0]]);
                    output.push_media(Media::Audio, self.audio[1], *token_count)?;
                    output.push_tokens(&[self.audio[2]]);
                }
                ContentPart::Video { token_count, timestamps } => {
                    if timestamps.is_empty() || !timestamps.is_sorted() {
                        return Err(RendererError::InvalidConversation {
                            message: "video timestamps must be non-empty and in presentation order".to_string(),
                        });
                    }

                    for (index, &seconds) in timestamps.iter().enumerate() {
                        let prefix = if index == 0 { text.as_str() } else { " " };
                        let label = format!("{prefix}{:02}:{:02} ", seconds / 60, seconds % 60);
                        output.push_text(&self.tokenizer, &label)?;
                        output.push_tokens(&[self.image[0]]);
                        output.push_media(Media::Video, self.video, *token_count)?;
                        output.push_tokens(&[self.image[2]]);
                    }
                }
            }
            text.clear();
        }

        output.push_text(&self.tokenizer, &text)
    }

    /// Emits a tool payload, interpreting only format-controlled quotation marks as special identifiers.
    fn render_payload(&self, output: &mut Rendering, payload: &str) -> Result<(), RendererError> {
        for (index, text) in payload.split(QUOTE).enumerate() {
            if index != 0 {
                output.push_tokens(&[self.quote]);
            }
            output.push_text(&self.tokenizer, text)?;
        }
        Ok(())
    }

    /// Resolves the function by call identifier before falling back to a supplied tool name.
    fn render_response(
        &self,
        output: &mut Rendering,
        calls: &[ToolCall],
        response: &Message,
    ) -> Result<(), RendererError> {
        if !response.tool_calls().is_empty() || response.reasoning().is_some() {
            return Err(RendererError::InvalidConversation {
                message: "only assistant turns may contain calls or reasoning".to_string(),
            });
        }

        let id = response.tool_call_id();
        let mut matching = calls.iter().filter(|call| call.id() == id);
        let call = matching.next();
        if calls.len() > 1 && (id.is_none() || call.is_none() || matching.next().is_some()) {
            return Err(RendererError::InvalidConversation {
                message: "a parallel tool result must identify exactly one call by ID".to_string(),
            });
        }

        let name = call.map(ToolCall::name).or(response.name()).unwrap_or("unknown");
        validate_name(name)?;
        let mut text = String::new();
        for part in response.content() {
            let ContentPart::Text(value) = part else {
                return Err(RendererError::InvalidConversation { message: "tool results require text".to_string() });
            };
            text.push_str(value);
        }

        self.render_payload(output, &format!("response:{name}{{value:{}}}", quoted(&text)?))?;
        output.push_tokens(&[self.response_end]);
        Ok(())
    }

    /// A special token in the middle of sampled text would change the interpretation of the message.
    fn decode_text(&self, tokens: &[TokenId]) -> Result<String, RendererError> {
        if tokens.iter().any(|&token| self.tokenizer.is_special(token)) {
            return Err(RendererError::MalformedResponse {
                message: "unexpected control token in assistant text".to_string(),
            });
        }
        Ok(self.tokenizer.decode(tokens, false)?)
    }

    /// Converts the quote delimiters, bare keys and `None` spelling of a sampled tool call to JSON. Delegate validation
    /// of the structure, numbers and nesting depth to [`JsonValue::parse`].
    fn parse_call(&self, tokens: &[TokenId]) -> Result<ToolCall, RendererError> {
        let mut parts = tokens.split(|&token| token == self.quote);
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
                    json.push_str(&JsonValue::String(word.to_string()).to_json(false)?);
                } else if word == "None" {
                    json.push_str("null");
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
            json.push_str(&JsonValue::String(self.decode_text(text)?).to_json(false)?);
            syntax = self.decode_text(rest)?;
        }

        let arguments = JsonValue::parse(&json).map_err(|error| RendererError::MalformedResponse {
            message: format!("invalid tool arguments for `{name}`: {error}"),
        })?;
        ToolCall::new(name, arguments)
    }
}

impl<T: Tokenizer> Renderer for Gemma4Renderer<T> {
    fn render(&self, conversation: &Conversation) -> Result<RenderedConversation, RendererError> {
        self.render_turns(conversation, false)
    }

    fn render_prompt(&self, conversation: &Conversation) -> Result<RenderedConversation, RendererError> {
        self.render_turns(conversation, true)
    }

    fn stop_tokens(&self) -> &[TokenId] {
        &self.stops
    }

    fn parse(&self, tokens: &[TokenId]) -> Result<Message, RendererError> {
        let mut tokens = match tokens.split_last() {
            Some((last, rest)) if self.stops.contains(last) => rest,
            _ => tokens,
        };
        let mut message = Message::new(Role::Assistant);
        if let Some(rest) = tokens.strip_prefix(&[self.channel[0]]) {
            let end = rest.iter().position(|&token| token == self.channel[1]).ok_or_else(|| {
                RendererError::MalformedResponse { message: "unterminated thought channel".to_string() }
            })?;
            let channel = self.decode_text(&rest[..end])?;
            let thought = channel.strip_prefix("thought\n").ok_or_else(|| RendererError::MalformedResponse {
                message: "expected a `thought` channel".to_string(),
            })?;
            if !thought.is_empty() {
                message = message.with_reasoning(thought.strip_suffix('\n').unwrap_or(thought));
            }
            tokens = &rest[end + 1..];
        }

        while let Some(rest) = tokens.strip_prefix(&[self.call[0]]) {
            let end = rest
                .iter()
                .position(|&token| token == self.call[1])
                .ok_or_else(|| RendererError::MalformedResponse { message: "unterminated tool call".to_string() })?;
            message = message.with_tool_call(self.parse_call(&rest[..end])?);
            tokens = &rest[end + 1..];
        }

        if !tokens.is_empty() {
            message = message.with_content_part(ContentPart::Text(self.decode_text(tokens)?));
        }
        Ok(message)
    }
}

/// String delimiter in tool declarations, calls and results.
const QUOTE: &str = "<|\"|>";

/// Checks a function name or an unquoted object key before embedding it in the tool grammar.
fn validate_name(name: &str) -> Result<(), RendererError> {
    if name.is_empty() || name.contains(['{', '}', '[', ']', ',', ':', '"', '\\']) || name.trim() != name {
        return Err(RendererError::InvalidConversation {
            message: format!("invalid Gemma 4 tool name or key `{name}`"),
        });
    }

    Ok(())
}

/// Quotes a tool payload. A literal delimiter inside the value has no escape in the template.
fn quoted(text: &str) -> Result<String, RendererError> {
    if text.contains(QUOTE) {
        return Err(RendererError::InvalidConversation {
            message: format!("Gemma 4 tool strings cannot contain `{QUOTE}`"),
        });
    }

    Ok(format!("{QUOTE}{text}{QUOTE}"))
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

/// Formats a value in Gemma's tool grammar. Keys inside calls and responses are bare, even in nested objects.
fn argument(value: &JsonValue, quote_keys: bool) -> Result<String, RendererError> {
    match value {
        JsonValue::Null => Ok("None".to_string()),
        JsonValue::Boolean(_) | JsonValue::Integer(_) | JsonValue::Float(_) => Ok(value.to_json(false)?),
        JsonValue::String(text) => quoted(text),
        JsonValue::Array(items) => {
            let items = items.iter().map(|item| argument(item, quote_keys)).collect::<Result<Vec<_>, _>>()?;
            Ok(format!("[{}]", items.join(",")))
        }
        JsonValue::Object(_) => {
            let mut fields = Vec::new();
            for (key, value) in sorted_entries(value)? {
                let key = if quote_keys {
                    quoted(key)?
                } else {
                    validate_name(key)?;
                    key.clone()
                };
                fields.push(format!("{key}:{}", argument(value, quote_keys)?));
            }
            Ok(format!("{{{}}}", fields.join(",")))
        }
    }
}

/// Formats a function declaration. The outer parameter schema and individual properties have different field orders.
fn declaration(tool: &Tool) -> Result<String, RendererError> {
    validate_name(tool.name())?;
    let mut text = format!("declaration:{}{{description:{}", tool.name(), quoted(tool.description())?);
    match tool.parameters() {
        JsonValue::Null => {}
        JsonValue::Object(entries) if entries.is_empty() => {}
        parameters => {
            text.push_str(",parameters:");
            text.push_str(&schema(parameters, true)?);
        }
    }
    text.push('}');
    Ok(text)
}

/// Formats a property of a function schema, preserving nested array and object declarations.
fn schema(value: &JsonValue, root: bool) -> Result<String, RendererError> {
    let Some(JsonValue::String(kind)) = value.get("type") else {
        return Err(RendererError::InvalidConversation {
            message: "Gemma 4 function schemas require a string `type`".to_string(),
        });
    };

    let kind = kind.to_uppercase();
    let mut fields = Vec::new();
    if !root {
        if let Some(JsonValue::String(description)) = value.get("description")
            && !description.is_empty()
        {
            fields.push(format!("description:{}", quoted(description)?));
        }
        if kind == "STRING"
            && let Some(choices @ JsonValue::Array(items)) = value.get("enum")
            && !items.is_empty()
        {
            fields.push(format!("enum:{}", argument(choices, true)?));
        }
        if kind == "ARRAY"
            && let Some(items @ JsonValue::Object(entries)) = value.get("items")
            && !entries.is_empty()
        {
            fields.push(format!("items:{}", array_items(items)?));
        }
        if matches!(value.get("nullable"), Some(JsonValue::Boolean(true))) {
            fields.push("nullable:true".to_string());
        }
    }

    if root || kind == "OBJECT" {
        if let Some(properties) = value.get("properties") {
            if !root || !matches!(properties, JsonValue::Object(entries) if entries.is_empty()) {
                fields.push(format!("properties:{}", properties_text(properties)?));
            }
        } else if !root {
            fields.push(format!("properties:{}", properties_text(value)?));
        }
        if let Some(required @ JsonValue::Array(items)) = value.get("required")
            && !items.is_empty()
        {
            fields.push(format!("required:{}", argument(required, true)?));
        }
    }

    fields.push(format!("type:{}", quoted(&kind)?));
    Ok(format!("{{{}}}", fields.join(",")))
}

/// Formats the property map, omitting the standard schema keys skipped by the release template.
fn properties_text(properties: &JsonValue) -> Result<String, RendererError> {
    let mut fields = Vec::new();
    for (key, value) in sorted_entries(properties)? {
        if !matches!(key.as_str(), "description" | "type" | "properties" | "required" | "nullable") {
            validate_name(key)?;
            fields.push(format!("{key}:{}", schema(value, false)?));
        }
    }
    Ok(format!("{{{}}}", fields.join(",")))
}

/// Formats an array element definition. The release template sorts these fields and uppercases type names.
fn array_items(items: &JsonValue) -> Result<String, RendererError> {
    let mut fields = Vec::new();
    for (key, value) in sorted_entries(items)? {
        if matches!(value, JsonValue::Null) {
            continue;
        }

        validate_name(key)?;
        let field = match (key.as_str(), value) {
            ("properties", _) => properties_text(value)?,
            ("type", JsonValue::String(name)) => quoted(&name.to_uppercase())?,
            ("type", JsonValue::Array(names)) => {
                let mut types = Vec::new();
                for name in names {
                    let JsonValue::String(name) = name else {
                        return Err(RendererError::InvalidConversation {
                            message: "Gemma 4 array element type names must be strings".to_string(),
                        });
                    };
                    types.push(quoted(&name.to_uppercase())?);
                }
                format!("[{}]", types.join(","))
            }
            _ => argument(value, true)?,
        };
        fields.push(format!("{key}:{field}"));
    }
    Ok(format!("{{{}}}", fields.join(",")))
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use pretty_assertions::assert_eq;

    use crate::renderers::tests::TestTokenizer;
    use crate::{HuggingFaceTokenizer, SpecialTokenHandling};

    use super::*;

    /// Returns a renderer with one token per ordinary byte and separate control tokens.
    fn renderer(variant: Gemma4Variant) -> Gemma4Renderer<TestTokenizer> {
        let tokenizer = TestTokenizer::new(&[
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
        ]);
        Gemma4Renderer::new(tokenizer, variant).unwrap()
    }

    /// Constructs a tool interaction with reasoning, a response identified by call identifier and a continuation.
    fn tool_conversation() -> Conversation {
        let parameters = JsonValue::parse(
            r#"{
            "type":"object",
            "properties":{
                "days":{"type":"integer"},
                "city":{"type":"string","description":"City","enum":["Paris","Tokyo"]}
            },
            "required":["city"]
        }"#,
        )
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
    fn test_gemma_4_renderer_new() {
        assert!(matches!(
            Gemma4Renderer::new(TestTokenizer::new(&["<bos>"]), Gemma4Variant::E2B),
            Err(RendererError::MissingSpecialToken { token }) if token == "<eos>",
        ));
    }

    #[test]
    fn test_gemma_4_renderer_tokenizer() {
        assert_eq!(renderer(Gemma4Variant::Dense31B).tokenizer().token_id("<bos>"), Some(256));
    }

    #[test]
    fn test_gemma_4_renderer_render() {
        let renderer = renderer(Gemma4Variant::Unified12B);
        let conversation = Conversation::new(vec![
            Message::text(Role::System, " Be brief. "),
            Message::text(Role::User, " <turn|> "),
            Message::text(Role::Assistant, "<|channel>thought\nPrivate<channel|> Visible."),
        ]);
        let rendered = renderer.render(&conversation).unwrap();

        // A literal turn marker inside user content is a sequence of ordinary bytes.
        let expected =
            "<bos><|turn>system\nBe brief.<turn|>\n<|turn>user\n<turn|><turn|>\n<|turn>model\nVisible.<turn|>\n";
        assert_eq!(renderer.tokenizer().decode(rendered.tokens(), false), Ok(expected.to_string()));
        assert_eq!(rendered.tokens().iter().filter(|&&token| token == renderer.stops[1]).count(), 3);

        let sampled = rendered
            .tokens()
            .iter()
            .zip(rendered.supervision())
            .filter_map(|(&token, &supervised)| supervised.then_some(token))
            .collect::<Vec<_>>();
        assert_eq!(renderer.parse(&sampled), Ok(Message::text(Role::Assistant, "Visible.")));
    }

    #[test]
    fn test_gemma_4_renderer_render_tools() {
        let renderer = renderer(Gemma4Variant::Moe26BA4B);
        let conversation = tool_conversation();
        let rendered = renderer.render(&conversation).unwrap();
        let sampled = rendered
            .tokens()
            .iter()
            .zip(rendered.supervision())
            .filter_map(|(&token, &supervised)| supervised.then_some(token))
            .collect::<Vec<_>>();
        let expected = "<|channel>thought\nFind it.\n<channel|><|tool_call>call:weather{city:<|\"|>Paris<|\"|>,days:2}\
                        <tool_call|><|tool_response>Done.<turn|>";
        assert_eq!(renderer.tokenizer().decode(&sampled, false), Ok(expected.to_string()));

        // A tool observation continues the same turn with no additional model header.
        let with_result = Conversation::new(conversation.messages()[..3].to_vec());
        let prompt = renderer.render_prompt(&with_result).unwrap();
        let expected = "<bos><|turn>user\nParis?<turn|>\n<|turn>model\n<|channel>thought\nFind it.\n<channel|>\
                        <|tool_call>call:weather{city:<|\"|>Paris<|\"|>,days:2}<tool_call|>\
                        <|tool_response>response:weather{value:<|\"|>Sunny!<|\"|>}<tool_response|>";
        assert_eq!(renderer.tokenizer().decode(prompt.tokens(), false), Ok(expected.to_string()));
    }

    #[test]
    fn test_gemma_4_renderer_render_parallel_tools() {
        let renderer = renderer(Gemma4Variant::E4B);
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
        let rendered = renderer.render(&conversation).unwrap();
        let expected = "<bos><|turn>model\n<|tool_call>call:weather{}<tool_call|><|tool_call>call:time{}<tool_call|>\
                        <|tool_response>response:time{value:<|\"|>Noon<|\"|>}<tool_response|>\
                        <|tool_response>response:weather{value:<|\"|>Sunny<|\"|>}<tool_response|>";
        assert_eq!(renderer.tokenizer().decode(rendered.tokens(), false), Ok(expected.to_string()));
        let markers = rendered
            .tokens()
            .iter()
            .zip(rendered.supervision())
            .filter_map(|(&token, &supervised)| (token == renderer.stops[2]).then_some(supervised))
            .collect::<Vec<_>>();
        assert_eq!(markers, [true, false]);

        // Two absent IDs must not associate both observations with the last function.
        let ambiguous = Conversation::new(vec![
            Message::new(Role::Assistant).with_tool_call(first).with_tool_call(second),
            Message::text(Role::Tool, "Sunny").with_name("weather"),
        ]);
        assert!(matches!(
            renderer.render(&ambiguous),
            Err(RendererError::InvalidConversation { message })
                if message == "a parallel tool result must identify exactly one call by ID",
        ));
    }

    #[test]
    fn test_gemma_4_renderer_render_thought_history() {
        let renderer = renderer(Gemma4Variant::E2B);
        let mut history = tool_conversation().messages().to_vec();
        history.push(Message::text(Role::User, "Tomorrow?"));
        let conversation = Conversation::new(history).with_reasoning_effort(ReasoningEffort::Named("enabled".into()));
        let rendered = renderer.render(&conversation).unwrap();
        assert!(rendered.tokens().contains(&renderer.think));
        assert!(!rendered.tokens().contains(&renderer.channel[0]));
    }

    #[test]
    fn test_gemma_4_renderer_render_media() {
        let renderer = renderer(Gemma4Variant::E4B);
        let message = Message::new(Role::User)
            .with_content_part(ContentPart::Image { token_count: 2 })
            .with_content_part(ContentPart::Video { token_count: 1, timestamps: vec![1, 65] })
            .with_content_part(ContentPart::Audio { token_count: 3 });
        let rendered = renderer.render(&Conversation::new(vec![message])).unwrap();
        let expected = "<bos><|turn>user\n<|image><|image|><|image|><image|>00:01 <|image><|video|><image|> \
                        01:05 <|image><|video|><image|><|audio><|audio|><|audio|><|audio|><audio|><turn|>\n";
        assert_eq!(renderer.tokenizer().decode(rendered.tokens(), false), Ok(expected.to_string()));
        assert_eq!(rendered.image_spans(), std::slice::from_ref(&(8..10)));
        assert_eq!(rendered.video_spans(), &[18..19, 28..29]);
        assert_eq!(rendered.audio_spans(), std::slice::from_ref(&(31..34)));
    }

    #[test]
    fn test_gemma_4_renderer_render_errors() {
        let renderer = renderer(Gemma4Variant::Dense31B);
        let media = |part| Conversation::new(vec![Message::new(Role::User).with_content_part(part)]);
        assert!(matches!(
            renderer.render(&media(ContentPart::Audio { token_count: 2 })),
            Err(RendererError::InvalidConversation { message })
                if message == "Gemma 4 31B and 26B-A4B do not accept audio",
        ));

        for count in [0, usize::MAX] {
            assert!(matches!(
                renderer.render(&media(ContentPart::Image { token_count: count })),
                Err(RendererError::InvalidConversation { message })
                    if message == format!("invalid media token count `{count}` at position 8 for capacity 262144"),
            ));
        }

        let conversation = Conversation::new(Vec::new()).with_tool(Tool::new("f").with_description(QUOTE));
        assert!(matches!(
            renderer.render(&conversation),
            Err(RendererError::InvalidConversation { message })
                if message == format!("Gemma 4 tool strings cannot contain `{QUOTE}`"),
        ));
    }

    #[test]
    fn test_gemma_4_renderer_render_prompt() {
        let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
        let prefix = "<bos><|turn>user\nHi<turn|>\n<|turn>model\n";
        for variant in [Gemma4Variant::E2B, Gemma4Variant::E4B] {
            let renderer = renderer(variant);
            let rendered = renderer.render_prompt(&conversation).unwrap();
            assert_eq!(renderer.tokenizer().decode(rendered.tokens(), false), Ok(prefix.to_string()));
        }

        let renderer = renderer(Gemma4Variant::Dense31B);
        let rendered = renderer.render_prompt(&conversation).unwrap();
        assert_eq!(
            renderer.tokenizer().decode(rendered.tokens(), false),
            Ok(format!("{prefix}<|channel>thought\n<channel|>"))
        );
        assert!(rendered.supervision().iter().all(|&supervised| !supervised));
    }

    #[test]
    #[ignore = "requires a Gemma 4 31B-IT tokenizer in `RYFT_MODELS_GEMMA_4_RELEASE_DIRECTORY`"]
    fn test_gemma_4_renderer_render_prompt_release_parity() {
        // Full expected identifiers from the 31B-IT chat template with Jinja 3.1.6 and tokenizers 0.23.3.
        let directory = std::env::var("RYFT_MODELS_GEMMA_4_RELEASE_DIRECTORY").unwrap();
        let tokenizer = HuggingFaceTokenizer::from_file(Path::new(&directory).join("tokenizer.json")).unwrap();
        let renderer = Gemma4Renderer::new(tokenizer, Gemma4Variant::Dense31B).unwrap();
        let conversation = Conversation::new(vec![Message::text(Role::User, " Paris? ")]);
        assert_eq!(
            renderer.render_prompt(&conversation).unwrap().tokens(),
            &[2, 105, 2364, 107, 50429, 236881, 106, 107, 105, 4368, 107, 100, 45518, 107, 101],
        );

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
        assert_eq!(renderer.stop_tokens(), &[1, 106, 50]);
    }

    #[test]
    fn test_gemma_4_renderer_stop_tokens() {
        assert_eq!(renderer(Gemma4Variant::E2B).stop_tokens(), &[257, 258, 259]);
    }

    #[test]
    fn test_gemma_4_renderer_parse() {
        let renderer = renderer(Gemma4Variant::E2B);
        let response = "<|channel>thought\nThink.\n<channel|><|tool_call>call:f{a:[true,None,{b:<|\"|>hi: {x}<|\"|>}]}\
                        <tool_call|><|tool_response>";
        let tokens = renderer.tokenizer().encode(response, SpecialTokenHandling::Parse).unwrap();
        let arguments = JsonValue::parse(r#"{"a":[true,null,{"b":"hi: {x}"}]}"#).unwrap();
        let expected = Message::new(Role::Assistant)
            .with_reasoning("Think.")
            .with_tool_call(ToolCall::new("f", arguments).unwrap());
        assert_eq!(renderer.parse(&tokens), Ok(expected));

        let malformed = "<|tool_call>call:f{x:<|turn>}<tool_call|>";
        let tokens = renderer.tokenizer().encode(malformed, SpecialTokenHandling::Parse).unwrap();
        assert!(matches!(
            renderer.parse(&tokens),
            Err(RendererError::MalformedResponse { message })
                if message == "unexpected control token in assistant text",
        ));
        assert!(matches!(
            renderer.parse(&[renderer.call[0]]),
            Err(RendererError::MalformedResponse { message }) if message == "unterminated tool call",
        ));
    }
}
