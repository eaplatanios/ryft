//! A [`Renderer`] turns a structured conversation into the tokens that a chat model expects and parses the tokens that
//! the model samples into an assistant message.
//!
//! A [`Conversation`] holds [`Message`]s, ordered [`ToolDeclaration`]s and an optional [`ReasoningEffort`].
//! Each message has a [`Role`] and a list of [`MessagePart`]s, such as text, reasoning and [`ToolCall`]s, in the order
//! in which its author wrote them. Tool arguments and parameter schemas are [`JsonValue`]s, which retain the key order
//! and number types that determine how the template spells JSON.
//!
//! Choose a [`Gemma4Renderer`], [`Glm5_2Renderer`], [`Inkling2Renderer`], [`KimiK2_6Renderer`], [`Mistral5Renderer`] or
//! [`MuseGlimmer1_5Renderer`] for the model and supply its [`Tokenizer`]. [`Renderer::render`] produces a
//! [`RenderedConversation`] with the tokens, a supervision mask marking which tokens the model learns to predict, and
//! ranges of placeholders to replace with media features.
//!
//! Use [`Renderer::render_prompt`] to start a new response. To choose how the response starts, end the conversation
//! with an assistant message that is [incomplete](Message::with_is_complete). The remaining context is
//! [`Renderer::maximum_sequence_length`] minus the prompt length. Sample until one of the [`Renderer::stop_tokens`] or
//! the token limit, then call [`Renderer::parse`] to interpret the response. To show or speak the response while the
//! model samples it, use [`Renderer::response_parser`] as described in [`responses`]. Parsing can lose information such
//! as the spelling of tool arguments and the names of authors. Keep the [sampled tokens](#sampled-tokens) for replay.
//!
//! Use [`Renderer::render_with_alignment`] to find the messages that a token comes from and the tokens of each [`Turn`]
//! and [`Region`] of the conversation. It returns the same tokens and mask as [`Renderer::render`]. Use
//! [`Renderer::parse_with_regions`] to label the tokens of a sampled response with the same regions.
//!
//! # Message Parts
//!
//! A renderer writes the parts of a message in order, and parsing returns the parts of a response in the order in which
//! the model sampled them. Only Gemma 4 has a fixed order, in which the text of a message follows its tool calls and
//! their results. Each format can represent some parts and orders of an assistant message:
//!
//! | Format           | [Reasoning]            | [Commentary] | [Text]                  | [Tool calls]            |
//! | ---------------- | ---------------------- | ------------ | ----------------------- | ----------------------- |
//! | Gemma 4          | only as the first part | no           | written after the calls | written before the text |
//! | GLM 5.2          | only as the first part | no           | before the tool calls   | after all other parts   |
//! | Inkling 2        | any order              | no           | any order               | any order               |
//! | Kimi K2.6        | only as the first part | no           | before the tool calls   | after all other parts   |
//! | Mistral 5        | before the tool calls  | no           | before the tool calls   | after all other parts   |
//! | Muse Glimmer 1.5 | any order              | any order    | any order               | any order               |
//!
//! [Reasoning]: MessagePart::Reasoning
//! [Commentary]: MessagePart::Commentary
//! [Text]: ContentPart::Text
//! [Tool calls]: MessagePart::ToolCall
//!
//! Muse Glimmer 1.5 sends text before another part to `commentary`, so parsing returns that text as
//! [`MessagePart::Commentary`].
//!
//! Tool messages hold [`ToolResult`]s, whose output is text in every format. Inkling 2, Kimi K2.6 and Muse Glimmer 1.5
//! also accept images in it, and Gemma 4 also accepts JSON. None of the formats marks failed results. Kimi K2.6
//! requires [identifiers](ToolCall::with_id) for calls and results, which the other formats do not. The identifier of a
//! call has the form `functions.{name}:{index}`.
//!
//! # Declaring Tools
//!
//! A [`Tool`] declares a function. Its parameter schema describes the arguments the model should supply. Its optional
//! [return schema](Tool::with_return_schema) describes what the caller expects back. A [`ToolResult`] holds the
//! actual result. Each template chooses which fields to show the model.
//!
//! For example, declare a weather function on its own for Gemma or group it with other travel functions in a
//! [`ToolNamespace`] for Muse. Use the qualified name `travel.weather` for the call in Muse.
//!
//! ```rust
//! use ryft_sequences::{Conversation, JsonError, JsonValue, Tool, ToolDeclaration, ToolNamespace};
//!
//! # fn main() -> Result<(), JsonError> {
//! let weather = Tool::new("weather")
//!     .with_description("Look up the temperature.")
//!     .with_parameters(JsonValue::parse(r#"{"type":"object","properties":{"city":{"type":"string"}}}"#)?)
//!     .with_return_schema(JsonValue::parse(r#"{"type":"object","description":"Temperature in Celsius."}"#)?);
//! let standalone = Conversation::default().with_tool(weather.clone());
//! let grouped = Conversation::default().with_tool(ToolNamespace::new("travel").with_tool(weather));
//!
//! assert!(matches!(standalone.tools(), [ToolDeclaration::Function(_)]));
//! assert!(matches!(grouped.tools(), [ToolDeclaration::Namespace(namespace)] if namespace.name() == "travel"));
//! # Ok(())
//! # }
//! ```
//!
//! # Tool Arguments
//!
//! Use [`ToolCall::new`] to let the template format an object. If the client supplied JSON text and its spelling
//! matters, [`ToolCall::from_json`] keeps both the original string and the parsed object. Kimi K2.6 writes the
//! string verbatim. The other renderers use the parsed object.
//!
//! ```rust
//! use ryft_sequences::{RendererError, ToolCall};
//!
//! # fn main() -> Result<(), RendererError> {
//! let source = r#"{ "city": "Z\u00fcrich" }"#;
//! let verbatim = ToolCall::from_json("weather", source)?;
//! let structured = ToolCall::new("weather", verbatim.arguments().clone())?;
//! assert_eq!(verbatim.arguments(), structured.arguments());
//! assert_eq!(verbatim.arguments_json(), Some(source));
//! assert_eq!(structured.arguments_json(), None);
//! # Ok(())
//! # }
//! ```
//!
//! # Validation
//!
//! [`Conversation::validate`] checks the role and parts of each message. Rendering also checks the model's format.
//! Unsupported parts and failed tool results produce [`RendererError::InvalidConversation`]. A template can omit
//! metadata or change the order of parts. For example, Gemma 4 writes calls before the answer, and several formats
//! omit earlier reasoning. The renderer documentation describes these rules and the supported media.
//!
//! | Format           | Developer instructions    | Message names      | Tool results                         |
//! | ---------------- | ------------------------- | ------------------ | ------------------------------------ |
//! | Gemma 4          | leading system block      | omitted            | names or matching calls              |
//! | GLM 5.2          | rejected                  | omitted            | names and identifiers omitted        |
//! | Inkling 2        | rejected                  | assistant only     | name or all matches by identifier    |
//! | Kimi K2.6        | system token with author  | retained           | identifier required                  |
//! | Mistral 5        | rejected                  | omitted            | names and identifiers omitted        |
//! | Muse Glimmer 1.5 | system if first, else own | omitted            | name or last match by identifier     |
//!
//! A partial history can reference calls outside the conversation. To check a complete history, use
//! [`Conversation::validate_tool_history`]. For GLM and Mistral, use [`Conversation::validate_tool_result_order`]
//! before rendering. Supply results in call order because those models cannot recover their order from identifiers.
//!
//! # Media
//!
//! Pass the number of features produced by the media encoder to the renderer. Each [image](ContentPart::Image)
//! occupies one contiguous span. A Mistral [grid](ContentPart::ImageGrid) occupies one span per row. Iterate over
//! [`RenderedConversation::image_groups`] to place one image at a time. Replace only the embeddings at those positions
//! so that the row separators and the image terminator retain their token embeddings.
//!
//! ```rust
//! use ryft_sequences::{RenderedConversation, RendererError};
//!
//! # fn main() -> Result<(), RendererError> {
//! // Two rows of three patches each, with a row separator and a final image terminator.
//! let rendered = RenderedConversation::new(vec![10, 10, 10, 12, 10, 10, 10, 13], vec![false; 8])?
//!     .with_image_groups(vec![vec![0..3, 4..7]])?;
//! let rows = rendered.image_groups().next().unwrap();
//! let features = [1, 2, 3, 4, 5, 6];
//! let mut embeddings = [0; 8];
//! let mut offset = 0;
//! for row in rows {
//!     embeddings[row.clone()].copy_from_slice(&features[offset..offset + row.len()]);
//!     offset += row.len();
//! }
//! assert_eq!(embeddings, [1, 2, 3, 0, 4, 5, 6, 0]);
//! # Ok(())
//! # }
//! ```
//!
//! For Gemma 4, use [`ContentPart::video`] for equally sized frames or supply [`VideoFrame`]s with individual counts.
//! Each [video span](RenderedConversation::video_spans) covers one frame, excluding timestamps and delimiters.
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
//! Attach a fully sampled response to an assistant message with [`Message::with_sampled_tokens`].
//! Every renderer supervises those exact tokens and records their range in [`RenderedConversation::sampled_spans`]. If
//! sampling reached a stop token, the next rendering starts with the original prompt followed by the response, even
//! when more messages follow.
//!
//! This guarantee applies to valid conversations that fit in the context. Keep the renderer, tools and reasoning effort
//! fixed, retain all sampled responses and give each tool result a non-empty [name](ToolResult::with_name). Gemma 4 and
//! GLM 5.2 can drop authored reasoning when a later user message arrives, and Kimi K2.6 when a later authored assistant
//! message without tool calls does. Inkling 2 and Muse Glimmer 1.5 look up unnamed results by
//! [identifier](ToolResult::with_call_id) throughout the conversation, so reusing an identifier can change the name of
//! an earlier result.
//!
//! A token limit can stop sampling before a stop token. To resume the response, append the tokens so far as an
//! [incomplete](Message::with_is_complete) message and render the prompt again. It consists of the original prompt and
//! exactly these tokens, so the model continues where it stopped. Collect the tokens of all rounds in one list. Once
//! the model samples a stop token, store the whole list in one complete message.
//!
//! For an authored start, use [`RecordedResponse::from_prompts`] to preserve both its tokens and its supervision.
//! Replace the incomplete message with the recorded reply. To recover earlier parts when the format has already
//! opened a new block, parse the entire recording with the parser for the prompt *before* the incomplete message.
//! The parser for the continued prompt only sees the block being continued. For further rounds, append each new
//! sample to the same recording with [`RecordedResponse::append_sampled_tokens`].
//!
//! You can also leave the response unfinished in a complete message. When another message follows, the renderer
//! supplies the missing terminators as context. Neither a prompt nor another sampled response can follow the unfinished
//! tokens directly. Muse Glimmer 1.5 permits both after `<|eom|>` because the model continues its turn after that
//! marker. No message can follow sampled tokens that end the conversation.
//!
//! In this Mistral 5 example, a token limit interrupts the response `hi there`, which the model finishes in a second
//! round. The tokenizer has a token for `hi`, but the model samples `h` and `i` separately. The next prompt retains
//! those two tokens only when the assistant message carries its sampled tokens.
//!
//! ```rust
//! use ryft_sequences::{
//!     Conversation, HuggingFaceTokenizer, Message, Mistral5Renderer, RecordedResponse, Renderer, Role,
//!     SpecialTokenDecoding, Tokenizer,
//! };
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
//! // A model samples `h`, `i` and ` ` from the prompt and reaches a token limit. Resume right after these tokens.
//! let mut sampled = vec![11, 12, 5];
//! let unfinished = Message::new(Role::Assistant).with_sampled_tokens(sampled.clone()).with_is_complete(false);
//! let resumed_prompt = renderer.render_prompt(&conversation.clone().with_message(unfinished))?;
//! assert_eq!(resumed_prompt.tokens(), [prompt.tokens(), &sampled].concat());
//!
//! // The model samples `t`, `h`, `e`, `r`, `e` and `</s>` from the resumed prompt, which completes the response.
//! sampled.extend([17, 11, 8, 15, 8, 20]);
//! let response = renderer.parse(&sampled)?;
//! assert_eq!(response, Message::text(Role::Assistant, "hi there"));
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
//! // This time the caller supplies `h` and the model samples `i` and the end token.
//! let start = Message::text(Role::Assistant, "h").with_is_complete(false);
//! let continued = renderer.render_prompt(&conversation.clone().with_message(start))?;
//! let suffix = vec![12, 20];
//! let (reply, regions) = renderer.response_parser(&continued)?.parse(&suffix)?;
//! assert_eq!(reply, Message::text(Role::Assistant, "hi"));
//! assert_eq!(regions.extent(), 2);
//!
//! // Replace the incomplete message. Re-encoding "hi" would merge across the sampling boundary.
//! let recording = RecordedResponse::from_prompts(&prompt, &continued, suffix)?;
//! let reply = reply.with_recorded_response(recording);
//! let replay = renderer.render(&conversation.clone().with_message(reply.clone()))?;
//! let offset = prompt.tokens().len();
//! assert_eq!(&replay.tokens()[offset..], &[11, 12, 20]);
//! assert_eq!(replay.sampled_spans(), &[offset + 1..offset + 3]);
//!
//! // To edit the answer, let the template render its parts again.
//! let edited = reply.without_recording().with_text(" there");
//! assert_eq!(edited.sampled_tokens(), None);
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
//! `RYFT_GLM_5_2_RELEASE_DIRECTORY`, `RYFT_INKLING_2_RELEASE_DIRECTORY`, `RYFT_KIMI_K2_6_RELEASE_DIRECTORY` and
//! `RYFT_MUSE_GLIMMER_1_5_RELEASE_DIRECTORY` to the directories containing `tokenizer.json` for Gemma 4 31B-IT, GLM
//! 5.2, Inkling 2 Mini, Kimi K2.6 and Muse Glimmer 1.5 30B, respectively. The documentation of [`KimiK2_6Renderer`]
//! shows how to create that file. Set `RYFT_MISTRAL_5_RELEASE_DIRECTORY` to the directory containing `tekken.json`
//! for Mistral 5 Nano. Run the release tests with `cargo test -p ryft-sequences --lib -- --ignored renderers::`.

pub mod conversations;
pub mod gemma_4;
pub mod glm_5_2;
pub mod inkling_2;
pub mod json;
pub mod kimi_k2_6;
pub mod mistral_5;
pub mod muse_glimmer_1_5;
pub mod responses;
mod typescript;

pub use conversations::{
    ContentPart, Conversation, Message, MessagePart, ReasoningEffort, RecordedResponse, Role, Tool, ToolCall,
    ToolDeclaration, ToolNamespace, ToolOutput, ToolResult, VideoFrame,
};
pub use gemma_4::{Gemma4Renderer, Gemma4ResponseFormat, Gemma4Template};
pub use glm_5_2::{Glm5_2Renderer, Glm5_2ResponseFormat};
pub use inkling_2::{Inkling2Renderer, Inkling2ResponseFormat};
pub use json::{JsonError, JsonFormat, JsonValue};
pub use kimi_k2_6::{KimiK2_6Renderer, KimiK2_6ResponseFormat};
pub use mistral_5::{Mistral5Renderer, Mistral5ResponseFormat};
pub use muse_glimmer_1_5::{MuseGlimmer1_5Renderer, MuseGlimmer1_5ResponseFormat};
pub use responses::{
    MarkerScanner, ResponseBuilder, ResponseEvent, ResponseFormat, ResponseParser, ResponsePartKind, ResponsePiece,
    ResponseTextParser,
};

use std::mem::take;
use std::ops::Range;
use std::rc::Rc;
use std::slice::from_ref;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::{
    AlignedOutput, Alignment, AlignmentBuilder, AlignmentError, Annotations, Bytes, Processor, Projection,
    SpecialTokenDecoding, SpecialTokenEncoding, TokenId, Tokenizer, TokenizerError, Tokens,
};

// TODO(eaplatanios): Review this module.

/// Error produced when constructing a renderer, rendering a conversation, or parsing sampled tokens.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Error)]
pub enum RendererError {
    #[error(transparent)]
    Tokenizer(#[from] TokenizerError),

    #[error("the tokenizer reported an invalid alignment: {0}")]
    Alignment(#[from] AlignmentError),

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

/// Unit of positions that count the messages of a [`Conversation`], including those that a format merges or omits.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Messages;

/// Converts a [`Conversation`] into the tokens of one model format and parses the responses that the model samples.
/// Implementations must preserve [sampled tokens](crate::renderers#sampled-tokens) and their supervision.
///
/// # Tracing Tokens to Messages
///
/// [`Self::render_with_alignment`] and [`Self::render_prompt_with_alignment`] also report which messages, turns and
/// regions the tokens belong to. The conversations are the same as those of [`Self::render`] and
/// [`Self::render_prompt`], which skip the work of recording this information.
///
/// In the [`Alignment`] that these functions return, a token comes from every message whose text it encodes, so
/// adjacent messages can share a token. Supervised tokens in a [`RecordedResponse`] and media placeholders come from
/// the message that contains them. The formatted arguments of a tool call come from its message, including their
/// punctuation and markup but not special tokens. If a format repeats the name of a function in a tool result, the name
/// comes from the message that supplied it. Everything else is generated, including special tokens, tool declarations
/// and settings. Text that the format omits has no tokens.
///
/// The alignment has no exact boundaries, because a format can put delimiters between two messages and use a message in
/// several places. Use [`AnnotatedConversation::turns`] to find where the format starts and ends each turn.
///
/// # Example
///
/// Gemma 4 puts consecutive assistant messages in one turn and encodes their text together. In the following example,
/// the tokenizer merges the messages `A` and `B` into one token:
///
/// ```rust
/// # use ryft_sequences::{
/// #     Conversation, Gemma4Renderer, Gemma4Template, HuggingFaceTokenizer, Message, Projection, Renderer, Role,
/// # };
/// #
/// # const DEFINITION: &str = r#"{
/// #     "added_tokens": [
/// #         {"id": 14, "content": "<bos>", "special": true},
/// #         {"id": 15, "content": "<eos>", "special": true},
/// #         {"id": 16, "content": "<|turn>", "special": true},
/// #         {"id": 17, "content": "<turn|>", "special": true},
/// #         {"id": 18, "content": "<|think|>", "special": true},
/// #         {"id": 19, "content": "<|channel>", "special": true},
/// #         {"id": 20, "content": "<channel|>", "special": true},
/// #         {"id": 21, "content": "<|tool>", "special": true},
/// #         {"id": 22, "content": "<tool|>", "special": true},
/// #         {"id": 23, "content": "<|tool_call>", "special": true},
/// #         {"id": 24, "content": "<tool_call|>", "special": true},
/// #         {"id": 25, "content": "<|tool_response>", "special": true},
/// #         {"id": 26, "content": "<tool_response|>", "special": true},
/// #         {"id": 27, "content": "<|\"|>", "special": true},
/// #         {"id": 28, "content": "<|image>", "special": true},
/// #         {"id": 29, "content": "<|image|>", "special": true},
/// #         {"id": 30, "content": "<image|>", "special": true},
/// #         {"id": 31, "content": "<|video|>", "special": true},
/// #         {"id": 32, "content": "<|audio>", "special": true},
/// #         {"id": 33, "content": "<|audio|>", "special": true},
/// #         {"id": 34, "content": "<audio|>", "special": true}
/// #     ],
/// #     "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
/// #     "decoder": {"type": "ByteLevel"},
/// #     "model": {
/// #         "type": "BPE",
/// #         "vocab": {
/// #             "A": 0, "B": 1, "AB": 2, "H": 3, "d": 4, "e": 5, "i": 6, "l": 7, "m": 8, "o": 9, "r": 10,
/// #             "s": 11, "u": 12, "Ċ": 13
/// #         },
/// #         "merges": [["A", "B"]]
/// #     }
/// # }"#;
/// #
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let tokenizer = HuggingFaceTokenizer::from_json(DEFINITION)?;
/// let renderer = Gemma4Renderer::new(tokenizer, Gemma4Template::Unified12B)?;
/// let conversation = Conversation::new(vec![
///     Message::text(Role::User, "Hi"),
///     Message::text(Role::Assistant, "A"),
///     Message::text(Role::Assistant, "B"),
/// ]);
/// let (conversation, alignment) = renderer.render_with_alignment(&conversation)?.into_parts();
///
/// // The token `AB` at position 18 comes from messages 1 and 2.
/// assert_eq!(alignment.sources(&[18..19])?, [1..3]);
///
/// // Message 2 overlaps that token, but it takes both messages to contain it.
/// assert_eq!(alignment.targets(&[2..3], Projection::Overlapping)?, [18..19]);
/// assert!(alignment.targets(&[2..3], Projection::Contained)?.is_empty());
/// assert_eq!(alignment.targets(&[1..3], Projection::Contained)?, [18..19]);
///
/// // The format generates `<turn|>` at position 19 to close the turn that both messages share.
/// assert!(alignment.sources(&[19..20])?.is_empty());
/// let (range, turn) = conversation.turns().spans_at(19)?.next().unwrap();
/// assert_eq!(range, &(11..20));
/// assert_eq!(turn.messages(), [1, 2]);
///
/// // The model learns to predict the tokens after the header of the turn, including `<turn|>`.
/// let supervision = conversation.rendered().supervision();
/// let targets = range.clone().filter(|position| supervision[*position]).collect::<Vec<_>>();
/// assert_eq!(targets, [18, 19]);
/// # Ok(())
/// # }
/// ```
pub trait Renderer {
    /// Returns the number of tokens that fit in the context, including media placeholders and the generation prefix.
    fn maximum_sequence_length(&self) -> usize;

    /// Renders `conversation` with supervision and media placeholder spans. For an assistant message with a
    /// [recording](Message::recorded_response), the renderer preserves the prefix and its supervision and marks
    /// only the tokens the model sampled in [`RenderedConversation::sampled_spans`].
    ///
    /// If the last message is [incomplete](Message::with_is_complete), the tokens end after its last part or sampled
    /// token, without the tokens that end the message. Training on them teaches the model the start of the response but
    /// not to stop there.
    ///
    /// The default implementation calls [`Self::render_with_alignment`] and drops the alignment and the labels.
    /// Renderers override this function to avoid the work of recording them.
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::InvalidConversation`] for unsupported inputs, invalid sampled tokens or a conversation
    /// that exceeds [`Self::maximum_sequence_length`]. Encoding text or serializing tool data can return
    /// [`RendererError::Tokenizer`] or [`RendererError::Json`], respectively. A Mistral image grid requires the
    /// image tokens in the vocabulary and otherwise returns [`RendererError::MissingSpecialToken`].
    #[inline]
    fn render(&self, conversation: &Conversation) -> Result<RenderedConversation, RendererError> {
        Ok(self.render_with_alignment(conversation)?.into_parts().0.into_rendered())
    }

    /// Renders `conversation` like [`Self::render`] and aligns the tokens with its messages.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::render`], or [`RendererError::Alignment`] if the tokenizer reports an alignment
    /// that does not match the text.
    fn render_with_alignment(
        &self,
        conversation: &Conversation,
    ) -> Result<AlignedOutput<Messages, Tokens, AnnotatedConversation>, RendererError>;

    /// Renders the context for a new assistant response, including the model's generation prefix, if any. The prefix
    /// itself is never supervised.
    ///
    /// If the last message is [incomplete](Message::with_is_complete), the model continues that message instead. The
    /// prompt consists of the prompt for the messages before it, followed by its
    /// [recorded response](Message::recorded_response) or, if it has none, by its parts. The last part stays open if
    /// it is text, commentary or reasoning, so the model continues it in the middle. A tool call is always complete, so
    /// the model continues after it with another part or ends the message. If the format has a prefix for the next part
    /// (e.g., `<|start|>assistant` in Muse Glimmer 1.5), the prompt then ends with that prefix. Mistral 5 prompts end
    /// like this:
    ///
    /// ```text
    /// Parts of the incomplete message      End of the prompt
    /// ───────────────────────────────      ─────────────────────────────────
    /// Reasoning("Add")                     [/INST][THINK]Add
    /// Reasoning("Add"), Text("2 + 2 =")    [/INST][THINK]Add[/THINK]2 + 2 =
    /// ToolCall(add({}))                    [/INST][TOOL_CALLS]add[ARGS]{}
    /// ```
    ///
    /// The default implementation calls [`Self::render_prompt_with_alignment`] and drops the alignment and the labels.
    /// Renderers override this function to avoid the work of recording them.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::render`] or [`RendererError::InvalidConversation`] when the format cannot start a
    /// response here (e.g., after a conversation terminator or after unfinished sampled tokens of a complete message).
    #[inline]
    fn render_prompt(&self, conversation: &Conversation) -> Result<RenderedConversation, RendererError> {
        Ok(self.render_prompt_with_alignment(conversation)?.into_parts().0.into_rendered())
    }

    /// Renders `conversation` like [`Self::render_prompt`] and aligns the tokens with its messages. The generation
    /// prefix has a generated origin and the label [`Region::GenerationPrefix`].
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::render_prompt`], or [`RendererError::Alignment`] if the tokenizer reports an
    /// alignment that does not match the text.
    fn render_prompt_with_alignment(
        &self,
        conversation: &Conversation,
    ) -> Result<AlignedOutput<Messages, Tokens, AnnotatedConversation>, RendererError>;

    /// Returns a [`Processor`] that calls [`Self::render_with_alignment`].
    #[inline]
    fn conversation_processor(&self) -> ConversationProcessor<'_, Self>
    where
        Self: Sized,
    {
        ConversationProcessor { renderer: self, prompt: false }
    }

    /// Returns a [`Processor`] that calls [`Self::render_prompt_with_alignment`].
    #[inline]
    fn prompt_processor(&self) -> ConversationProcessor<'_, Self>
    where
        Self: Sized,
    {
        ConversationProcessor { renderer: self, prompt: true }
    }

    /// Returns the token identifiers at which sampling of an assistant turn stops.
    fn stop_tokens(&self) -> &[TokenId];

    /// Parses one sampled assistant turn with or without its trailing stop token. The returned message contains only
    /// the parsed parts, in the order of the tokens. Keep the original [sampled tokens](Message::with_sampled_tokens)
    /// for replay, even if parsing fails.
    ///
    /// The result does not depend on the prompt. If the prompt opens a thought channel or continues an incomplete
    /// message, call [`ResponseParser::parse`] on the [`Self::response_parser`] for that prompt instead.
    ///
    /// Parsing treats one text block as a scalar string unless an empty block accompanies other parts. The returned
    /// message is always [complete](Message::is_complete), even without a stop token, because samplers can omit it.
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::MalformedResponse`] for malformed output or tokens after a stop token, and
    /// [`RendererError::Tokenizer`] if decoding fails.
    #[inline]
    fn parse(&self, tokens: &[TokenId]) -> Result<Message, RendererError> {
        Ok(self.parse_with_regions(tokens)?.0)
    }

    /// Parses `tokens` like [`Self::parse`] and labels the tokens of each part of the message with its [`Region`], in
    /// which the message has index 0. The annotations cover all of `tokens`, including a stop token.
    ///
    /// A region covers the same tokens as the one that [`Self::render_with_alignment`] reports for the same part of a
    /// message without [sampled tokens](Message::with_sampled_tokens), including delimiters. That function does not
    /// label the parts of sampled tokens, so use this one for them. The first region can lack a header that the prompt
    /// already contains, and the last one can lack its closing delimiter if sampling stopped early. A part without
    /// tokens has no region.
    ///
    /// To find the text that a token inside a region contributes to, use [`Tokenizer::decode_with_alignment`] on the
    /// tokens of that region.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::parse`].
    #[inline]
    fn parse_with_regions(&self, tokens: &[TokenId]) -> Result<(Message, Annotations<Tokens, Region>), RendererError> {
        self.response_parser(&RenderedConversation::default())?.parse(tokens)
    }

    /// Returns a parser for the response to `prompt`, a result of [`Self::render_prompt`]. It takes the tokens in
    /// chunks while the model samples them and returns the new text and the finished parts. See [`responses`] for an
    /// overview.
    ///
    /// The parser starts where the prompt ends. The generation prefix can already open a thought channel, and the
    /// prompt can continue an [incomplete](Message::with_is_complete) message. The parser includes the
    /// [continued tokens](RenderedConversation::continued_tokens) in the final message without emitting events for
    /// them. Earlier blocks before the last Muse assistant opener are outside this range. To recover those blocks,
    /// parse the [full recording](RecordedResponse::tokens) from the prompt preceding the incomplete message.
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::MalformedResponse`] if `prompt` continues a message that is malformed, and
    /// [`RendererError::Tokenizer`] if decoding fails.
    fn response_parser(&self, prompt: &RenderedConversation) -> Result<ResponseParser<'_>, RendererError>;
}

/// [`Processor`] that renders a [`Conversation`] with a [`Renderer`]. Create one with
/// [`Renderer::conversation_processor`] or [`Renderer::prompt_processor`].
///
/// The renderer only labels the tokens when it also aligns them, so [`Processor::process`] is not faster than
/// [`Processor::process_with_alignment`].
#[derive(Clone, Debug)]
pub struct ConversationProcessor<'o, R> {
    /// Renderer of the conversation.
    renderer: &'o R,

    /// Whether to render the context for a new assistant response instead of complete turns.
    prompt: bool,
}

impl<R: Renderer> Processor<Conversation> for ConversationProcessor<'_, R> {
    type Source = Messages;
    type Target = Tokens;
    type Output = AnnotatedConversation;
    type Error = RendererError;

    fn process_with_alignment(
        &self,
        conversation: &Conversation,
    ) -> Result<AlignedOutput<Messages, Tokens, AnnotatedConversation>, RendererError> {
        if self.prompt {
            self.renderer.render_prompt_with_alignment(conversation)
        } else {
            self.renderer.render_with_alignment(conversation)
        }
    }
}

/// Implements [`Renderer`] for a pointer to a renderer `R` by forwarding every function to that renderer.
macro_rules! impl_renderer_for_pointer {
    // Accepts the pointer type, which must dereference to `R`.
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
            fn render_with_alignment(
                &self,
                conversation: &Conversation,
            ) -> Result<AlignedOutput<Messages, Tokens, AnnotatedConversation>, RendererError> {
                (**self).render_with_alignment(conversation)
            }

            #[inline]
            fn render_prompt(&self, conversation: &Conversation) -> Result<RenderedConversation, RendererError> {
                (**self).render_prompt(conversation)
            }

            #[inline]
            fn render_prompt_with_alignment(
                &self,
                conversation: &Conversation,
            ) -> Result<AlignedOutput<Messages, Tokens, AnnotatedConversation>, RendererError> {
                (**self).render_prompt_with_alignment(conversation)
            }

            #[inline]
            fn stop_tokens(&self) -> &[TokenId] {
                (**self).stop_tokens()
            }

            #[inline]
            fn parse(&self, tokens: &[TokenId]) -> Result<Message, RendererError> {
                (**self).parse(tokens)
            }

            #[inline]
            fn parse_with_regions(
                &self,
                tokens: &[TokenId],
            ) -> Result<(Message, Annotations<Tokens, Region>), RendererError> {
                (**self).parse_with_regions(tokens)
            }

            #[inline]
            fn response_parser(&self, prompt: &RenderedConversation) -> Result<ResponseParser<'_>, RendererError> {
                (**self).response_parser(prompt)
            }
        }
    };
}

impl_renderer_for_pointer!(&R);
impl_renderer_for_pointer!(Box<R>);
impl_renderer_for_pointer!(Rc<R>);
impl_renderer_for_pointer!(Arc<R>);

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

    /// Exclusive ends of the groups in [`Self::image_spans`]. Empty when each image occupies one span.
    image_ends: Vec<usize>,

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

    /// Sets the placeholder ranges of the images in presentation order, with one range per image. This replaces
    /// any previous grouping. Use [`Self::with_image_groups`] for images whose rows have separate ranges.
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::InvalidRenderedConversation`] if the spans violate the [span requirements](Self).
    pub fn with_image_spans(mut self, spans: Vec<Range<usize>>) -> Result<Self, RendererError> {
        self.validate_spans(&spans, Some(MediaKind::Image))?;
        self.image_spans = spans;
        self.image_ends.clear();
        Ok(self)
    }

    /// Sets the placeholder ranges grouped by image in presentation order. Each group contains the rows of one
    /// image, excluding separators. Use [`Self::with_image_spans`] when every image occupies a single range.
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::InvalidRenderedConversation`] for an empty group or ranges that violate the
    /// [span requirements](Self).
    pub fn with_image_groups(mut self, groups: Vec<Vec<Range<usize>>>) -> Result<Self, RendererError> {
        self.image_spans.clear();
        self.image_ends.clear();
        for (index, group) in groups.into_iter().enumerate() {
            if group.is_empty() {
                return Err(RendererError::InvalidRenderedConversation {
                    message: format!("image {index} must have at least one span"),
                });
            }

            let start = self.image_spans.len();
            self.image_spans.extend(group);
            self.end_image(start);
        }
        self.validate_spans(self.image_spans(), Some(MediaKind::Image))?;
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

    /// Returns the contiguous ranges of image placeholders in order. Each row of an image with row separators
    /// occupies a separate range. Use [`Self::image_groups`] to find which rows belong to the same image.
    #[inline]
    pub fn image_spans(&self) -> &[Range<usize>] {
        &self.image_spans
    }

    /// Iterates over the placeholder ranges of each image in order. A contiguous image has a single range. For a
    /// grid, write the features in row order, skipping the separators between ranges.
    pub fn image_groups(&self) -> impl ExactSizeIterator<Item = &[Range<usize>]> {
        let count = if self.image_ends.is_empty() { self.image_spans.len() } else { self.image_ends.len() };
        (0..count).map(|index| {
            if self.image_ends.is_empty() {
                return from_ref(&self.image_spans[index]);
            }

            let start = if index == 0 { 0 } else { self.image_ends[index - 1] };
            &self.image_spans[start..self.image_ends[index]]
        })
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
    /// that has them, in order. Each range includes only the supervised tokens that the model sampled. An authored
    /// prefix and any context the renderer supplies are outside the range, even if the prefix is supervised.
    #[inline]
    pub fn sampled_spans(&self) -> &[Range<usize>] {
        &self.sampled_spans
    }

    /// Returns the tokens at the end of this prompt that belong to the response that the model continues. These are the
    /// supervised tokens after the generation prefix and after the last of `stop_tokens`. There are none if the prompt
    /// does not continue an [incomplete](Message::with_is_complete) message.
    pub fn continued_tokens(&self, stop_tokens: &[TokenId]) -> &[TokenId] {
        let is_context = |(token, supervised): (&TokenId, &bool)| !supervised || stop_tokens.contains(token);
        let context = self.tokens.iter().zip(&self.supervision).rposition(is_context);
        &self.tokens[context.map_or(0, |position| position + 1)..]
    }

    /// Finishes the image starting at span `start`. The first image with several rows makes the boundaries of
    /// earlier images explicit. Formats with only contiguous images never allocate the index.
    fn end_image(&mut self, start: usize) {
        let end = self.image_spans.len();
        if self.image_ends.is_empty() {
            if end == start + 1 {
                return;
            }
            self.image_ends.extend(1..=start);
        }
        self.image_ends.push(end);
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

/// [`RenderedConversation`] with labels for its turns and for the parts of the conversation that its tokens represent.
///
/// [`Renderer::render_with_alignment`] returns this type together with the [`Alignment`] from the messages to the
/// tokens. The labels and the alignment answer different questions. For example, the tokens of a tool result can
/// include the name of a function that comes from an earlier message.
///
/// To train on an entire turn, combine its ranges with [`RenderedConversation::supervision`], which marks the tokens
/// that the model learns to predict, including the closing delimiter of the turn. To score a response that the model
/// sampled, use [`RenderedConversation::sampled_spans`].
#[derive(Clone, Debug, PartialEq)]
pub struct AnnotatedConversation {
    /// Conversation that the labels refer to.
    rendered: RenderedConversation,

    /// Labels of the tokens in each turn.
    turns: Annotations<Tokens, Turn>,

    /// Labels of the tokens in each region.
    regions: Annotations<Tokens, Region>,
}

impl AnnotatedConversation {
    /// Creates an [`AnnotatedConversation`] from `rendered` and the labels of its tokens.
    ///
    /// # Errors
    ///
    /// Returns [`RendererError::InvalidRenderedConversation`] if `turns` or `regions` are for a sequence whose extent
    /// differs from the number of tokens.
    pub fn new(
        rendered: RenderedConversation,
        turns: Annotations<Tokens, Turn>,
        regions: Annotations<Tokens, Region>,
    ) -> Result<Self, RendererError> {
        for (name, extent) in [("turns", turns.extent()), ("regions", regions.extent())] {
            if extent != rendered.tokens().len() {
                return Err(RendererError::InvalidRenderedConversation {
                    message: format!(
                        "the extent `{extent}` of the {name} differs from token count `{}`",
                        rendered.tokens().len(),
                    ),
                });
            }
        }

        Ok(Self { rendered, turns, regions })
    }

    /// Returns the conversation, which equals the output of [`Renderer::render`] or [`Renderer::render_prompt`].
    #[inline]
    pub fn rendered(&self) -> &RenderedConversation {
        &self.rendered
    }

    /// Returns the turns of the conversation.
    ///
    /// The range of a turn includes its role header and its closing delimiter, if it has them. Text that only separates
    /// turns, such as the line break after a Gemma 4 turn, belongs to none. If a format continues a turn after such
    /// text, the turn has several ranges with the same [index](Turn::index).
    #[inline]
    pub fn turns(&self) -> &Annotations<Tokens, Turn> {
        &self.turns
    }

    /// Returns the regions of the conversation. Adjacent regions can share a token. An item that the format omits or
    /// renders without tokens has no region.
    #[inline]
    pub fn regions(&self) -> &Annotations<Tokens, Region> {
        &self.regions
    }

    /// Returns the conversation without its labels.
    #[inline]
    pub fn into_rendered(self) -> RenderedConversation {
        self.rendered
    }
}

/// Turn of a [`RenderedConversation`].
///
/// The format decides which messages form a turn. In Inkling 2, Kimi K2.6 and Mistral 5, every message has its own
/// turn. Gemma 4 joins consecutive assistant messages and their tool results. GLM 5.2 joins consecutive tool messages.
/// Muse Glimmer 1.5 joins an assistant message with the next one if the first ends with `<|eom|>`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Turn {
    /// Position of this turn among the turns of the conversation.
    index: usize,

    /// Indices of the messages in this turn.
    messages: Vec<usize>,
}

impl Turn {
    /// Creates the [`Turn`] at position `index` among the turns of a conversation, with the messages at the indices
    /// `messages` of [`Conversation::messages`].
    pub fn new(index: usize, messages: Vec<usize>) -> Self {
        Self { index, messages }
    }

    /// Returns the position of this turn among the turns of the conversation, including turns without tokens. Ranges
    /// whose labels have the same index belong to the same turn.
    #[inline]
    pub fn index(&self) -> usize {
        self.index
    }

    /// Returns the indices in [`Conversation::messages`] of the messages in this turn, in the order in which the format
    /// renders them. There are none if the format adds the turn itself, such as a system turn that only declares tools
    /// or a new turn that so far consists of the generation prefix.
    #[inline]
    pub fn messages(&self) -> &[usize] {
        &self.messages
    }
}

/// Part of a [`RenderedConversation`] that represents one item of the [`Conversation`].
///
/// A region covers everything that the format renders for that item alone, including delimiters. For example, the
/// region of a tool call starts at the token that announces the call. Indices refer to the original conversation.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Region {
    /// Part at index `part` in the [parts](Message::parts) of the message at index `message`.
    Part { message: usize, part: usize },

    /// Declaration of the tool at index `tool` in [`Conversation::tools`].
    ToolDeclaration { tool: usize },

    /// Setting of the conversation or the renderer, such as the reasoning effort.
    Setting,

    /// Tokens at the end of a prompt that start the next response.
    GenerationPrefix,
}

/// Media feature group that replaces one contiguous span of placeholders.
enum MediaKind {
    Image,
    Audio,
    Video,
}

/// Text that [`RenderedConversationBuilder::encode_fragment`] encoded.
#[derive(Default)]
struct EncodedFragment {
    /// Tokens of the text.
    tokens: Vec<TokenId>,

    /// Relation between the messages and the tokens, or [`None`] if the text is empty or the builder does not record.
    alignment: Option<Alignment<Messages, Tokens>>,
}

/// Accumulates tokens and their aligned metadata for one model context.
///
/// [`Self::push_text`] extends the open fragment, whose text is encoded as a whole when the fragment ends. Tokens and
/// media end it because they follow its text, and so does a change of supervision, because each token has a single
/// supervision value. A format calls [`Self::end_fragment`] to encode adjacent text separately (e.g., because a prompt
/// can end there).
struct RenderedConversationBuilder<'o, T> {
    /// Tokenizer of the text.
    tokenizer: &'o T,

    /// Conversation under construction.
    output: RenderedConversation,

    /// Text of the open fragment, which is empty if there is none.
    fragment: String,

    /// Whether subsequent tokens come from the model.
    supervised: bool,

    /// Maximum number of tokens, including expanded media.
    capacity: usize,

    /// Origins and labels of the tokens, or [`None`] if the caller only needs the conversation.
    recording: Option<ConversationRecording>,
}

impl<'o, T: Tokenizer> RenderedConversationBuilder<'o, T> {
    /// Starts a new rendering with no supervision.
    fn new(tokenizer: &'o T, capacity: usize) -> Self {
        Self {
            tokenizer,
            output: RenderedConversation::default(),
            fragment: String::new(),
            supervised: false,
            capacity,
            recording: None,
        }
    }

    /// Starts a new rendering of `conversation` like [`Self::new`] that also records the origins and labels of its
    /// tokens. Finish it with [`Self::finish_with_alignment`].
    fn with_alignment(tokenizer: &'o T, capacity: usize, conversation: &Conversation) -> Self {
        let recording = ConversationRecording {
            message_count: conversation.messages().len(),
            origins: AlignmentBuilder::new(),
            fragment_origins: AlignmentBuilder::new(),
            turns: Vec::new(),
            turn_spans: Vec::new(),
            open_turn: None,
            regions: Vec::new(),
            closed_regions: Vec::new(),
            open_region: None,
        };
        Self { recording: Some(recording), ..Self::new(tokenizer, capacity) }
    }

    /// Sets whether the text and the tokens appended next are supervised. A change first ends the open fragment, whose
    /// text keeps its supervision.
    fn set_supervised(&mut self, supervised: bool) -> Result<(), RendererError> {
        if supervised != self.supervised {
            self.end_fragment()?;
            self.supervised = supervised;
        }
        Ok(())
    }

    /// Starts a turn at the next token and ends the previous one, if it is still open.
    fn begin_turn(&mut self) {
        self.end_turn();
        if let Some(recording) = &mut self.recording {
            recording.turns.push(Vec::new());
            recording.open_turn = Some(self.output.tokens.len());
        }
    }

    /// Continues the last turn at the next token if it ended.
    fn resume_turn(&mut self) {
        if let Some(recording) = &mut self.recording {
            recording.open_turn.get_or_insert(self.output.tokens.len());
        }
    }

    /// Adds the message at index `message` to the last turn.
    fn add_message(&mut self, message: usize) {
        if let Some(turn) = self.recording.as_mut().and_then(|recording| recording.turns.last_mut()) {
            turn.push(message);
        }
    }

    /// Ends the open turn after the last token.
    fn end_turn(&mut self) {
        debug_assert!(self.fragment.is_empty(), "a turn cannot start or end inside a fragment");
        if let Some(recording) = &mut self.recording
            && let Some(start) = recording.open_turn.take()
        {
            recording.turn_spans.push((start..self.output.tokens.len(), recording.turns.len() - 1));
        }
    }

    /// Starts `region` at the current position, which can be inside the open fragment. The previous region must have
    /// ended.
    fn begin_region(&mut self, region: Region) {
        if let Some(recording) = &mut self.recording {
            debug_assert!(recording.open_region.is_none(), "a region cannot start inside another one");
            recording.open_region = Some((self.output.tokens.len() + self.fragment.len(), region));
        }
    }

    /// Ends the open region at the current position, which can be inside the open fragment.
    fn end_region(&mut self) {
        if let Some(recording) = &mut self.recording
            && let Some((start, region)) = recording.open_region.take()
        {
            let end = self.output.tokens.len() + self.fragment.len();
            if start < end {
                recording.closed_regions.push((start..end, region));
            }
        }
    }

    /// Adds `text` to the open fragment without interpreting control strings. `message` is the index of the message
    /// that supplied the text, or [`None`] if the format generated it.
    fn push_text(&mut self, text: &str, message: Option<usize>) {
        let start = self.fragment.len();
        self.fragment.push_str(text);
        if let Some(recording) = &mut self.recording
            && !text.is_empty()
        {
            let bytes = start..self.fragment.len();
            match message {
                Some(message) => recording.fragment_origins.add_shared(message..message + 1, bytes),
                None => recording.fragment_origins.add_generated(bytes),
            }
        }
    }

    /// Adds `text`, the part at index `part` of the message at index `message`, to the open fragment and labels it.
    fn push_part(&mut self, text: &str, message: usize, part: usize) {
        self.begin_region(Region::Part { message, part });
        self.push_text(text, Some(message));
        self.end_region();
    }

    /// Encodes the open fragment and appends its tokens.
    fn end_fragment(&mut self) -> Result<(), RendererError> {
        let fragment = self.encode_fragment()?;
        self.push_fragment(&fragment)
    }

    /// Encodes the open fragment without appending its tokens, so that a format can use them several times.
    fn encode_fragment(&mut self) -> Result<EncodedFragment, RendererError> {
        if self.fragment.is_empty() {
            return Ok(EncodedFragment::default());
        }

        let fragment = match &mut self.recording {
            Some(recording) => recording.encode_fragment(self.tokenizer, &self.fragment, self.output.tokens.len()),
            None => self
                .tokenizer
                .encode(&self.fragment, SpecialTokenEncoding::Literal)
                .map(|tokens| EncodedFragment { tokens, alignment: None })
                .map_err(RendererError::from),
        };
        self.fragment.clear();
        fragment
    }

    /// Appends the tokens of `fragment` if they fit in the remaining context.
    fn push_fragment(&mut self, fragment: &EncodedFragment) -> Result<(), RendererError> {
        let start = self.output.tokens.len();
        self.append_tokens(&fragment.tokens)?;
        if let Some(recording) = &mut self.recording
            && let Some(alignment) = &fragment.alignment
        {
            recording.origins.add_alignment(alignment, 0, start);
        }
        Ok(())
    }

    /// Appends `tokens` that the format inserts, such as special tokens, if they fit in the remaining context.
    fn push_tokens(&mut self, tokens: &[TokenId]) -> Result<(), RendererError> {
        self.end_fragment()?;
        let start = self.output.tokens.len();
        self.append_tokens(tokens)?;
        if let Some(recording) = &mut self.recording {
            recording.origins.add_generated(start..self.output.tokens.len());
        }
        Ok(())
    }

    /// Reserves a contiguous span for the features from one image, audio clip or video frame in the message at index
    /// `message`.
    fn push_media(
        &mut self,
        media: MediaKind,
        placeholder: TokenId,
        count: usize,
        message: usize,
    ) -> Result<(), RendererError> {
        self.end_fragment()?;
        let start = self.output.tokens.len();
        if count == 0 {
            return Err(RendererError::InvalidConversation {
                message: format!("the media span at position {start} must not be empty"),
            });
        }
        self.validate_capacity(count)?;

        let span = self.append_placeholders(placeholder, count, message);
        match media {
            MediaKind::Image => {
                let start = self.output.image_spans.len();
                self.output.image_spans.push(span);
                self.output.end_image(start);
            }
            MediaKind::Audio => self.output.audio_spans.push(span),
            MediaKind::Video => self.output.video_spans.push(span),
        }
        Ok(())
    }

    /// Appends the rows of one image. Each row ends with a generated separator except the last, which ends with
    /// the image terminator. Check the whole grid before allocating or appending the first row.
    fn push_image_grid(
        &mut self,
        [placeholder, separator, terminator]: [TokenId; 3],
        rows: usize,
        columns: usize,
        message: usize,
    ) -> Result<(), RendererError> {
        self.end_fragment()?;
        if rows == 0 || columns == 0 {
            return Err(RendererError::InvalidConversation {
                message: "image grids must have non-zero rows and columns".to_string(),
            });
        }
        let count = columns.checked_add(1).and_then(|width| width.checked_mul(rows)).ok_or_else(|| {
            RendererError::InvalidConversation { message: "the image grid token count overflows usize".to_string() }
        })?;
        self.validate_capacity(count)?;

        let start = self.output.image_spans.len();
        for row in 0..rows {
            let span = self.append_placeholders(placeholder, columns, message);
            self.output.image_spans.push(span);
            let position = self.output.tokens.len();
            self.output.tokens.push(if row + 1 == rows { terminator } else { separator });
            self.output.supervision.push(false);
            if let Some(recording) = &mut self.recording {
                recording.origins.add_generated(position..position + 1);
            }
        }
        self.output.end_image(start);
        Ok(())
    }

    /// Appends one contiguous run of unsupervised features after its caller has checked the remaining capacity.
    fn append_placeholders(&mut self, placeholder: TokenId, count: usize, message: usize) -> Range<usize> {
        let start = self.output.tokens.len();
        let end = start + count;
        self.output.tokens.resize(end, placeholder);
        self.output.supervision.resize(end, false);
        if let Some(recording) = &mut self.recording {
            recording.origins.add_shared(message..message + 1, start..end);
        }
        start..end
    }

    /// Replays the recorded response of the assistant message at `index`, including the supervision of the authored
    /// prefix. Only the sampled suffix contributes to the sampled span. A sample can be malformed, so check its
    /// vocabulary and stop position without parsing. Returns the stop token if the model reached one.
    fn push_recorded_response(
        &mut self,
        response: &RecordedResponse,
        stop_tokens: &[TokenId],
        index: usize,
        is_complete: bool,
    ) -> Result<Option<TokenId>, RendererError> {
        self.end_fragment()?;
        let tokens = response.sampled_tokens();
        let Some(last) = tokens.last() else {
            return Err(RendererError::InvalidConversation {
                message: format!("the sampled tokens of the `assistant` message at index {index} must not be empty"),
            });
        };
        self.validate_capacity(response.tokens().len())?;

        // A prefix can contain a delimiter followed by another block. Only sampled stops end the response.
        let prefix = response.prefix_supervision();
        for (position, &token) in response.tokens()[..prefix.len()].iter().enumerate() {
            if self.tokenizer.token_bytes(token).is_none() {
                return Err(RendererError::InvalidConversation {
                    message: format!("unknown token `{token}` at prefix position {position} of message {index}"),
                });
            }
        }
        for (position, &token) in tokens.iter().enumerate() {
            if self.tokenizer.token_bytes(token).is_none() {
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
                        describe_token(self.tokenizer, token),
                    ),
                });
            }
        }

        let stop_token = Some(*last).filter(|token| stop_tokens.contains(token));
        if !is_complete && let Some(token) = stop_token {
            return Err(RendererError::InvalidConversation {
                message: format!(
                    "the incomplete message at index {index} cannot end with the stop token {}",
                    describe_token(self.tokenizer, token),
                ),
            });
        }

        let start = self.output.tokens.len();
        self.output.tokens.extend_from_slice(response.tokens());
        let end = self.output.tokens.len();
        self.output.supervision.extend_from_slice(prefix);
        self.output.supervision.resize(end, true);
        self.output.sampled_spans.push(start + prefix.len()..end);

        if let Some(recording) = &mut self.recording {
            // A template can reopen the assistant block between an authored call and the sample. Retain these
            // generated tokens as context without attributing them to the model.
            let mut position = start;
            for run in prefix.chunk_by(|left, right| left == right) {
                let range = position..position + run.len();
                if run[0] {
                    recording.origins.add_shared(index..index + 1, range);
                } else {
                    recording.origins.add_generated(range.clone());
                    recording.closed_regions.push((range, Region::GenerationPrefix));
                }
                position += run.len();
            }
            recording.origins.add_shared(index..index + 1, position..end);
        }
        Ok(stop_token)
    }

    /// Returns the completed conversation.
    fn finish(mut self) -> Result<RenderedConversation, RendererError> {
        self.end_fragment()?;
        Ok(self.output)
    }

    /// Returns the completed conversation with everything that [`Self::with_alignment`] recorded.
    fn finish_with_alignment(
        mut self,
    ) -> Result<AlignedOutput<Messages, Tokens, AnnotatedConversation>, RendererError> {
        self.end_fragment()?;
        self.end_turn();
        let recording = self.recording.expect("the builder should have been created with an alignment");
        let extent = self.output.tokens.len();
        let alignment = recording.origins.build(recording.message_count, extent)?;

        let spans = recording.turn_spans.into_iter().filter(|(span, _)| !span.is_empty());
        let turns = spans.map(|(span, index)| (span, Turn::new(index, recording.turns[index].clone())));
        let turns = Annotations::new(extent, turns).unwrap();
        let regions = recording.regions.into_iter().chain(recording.closed_regions);
        let regions = Annotations::new(extent, regions).unwrap();
        let conversation = AnnotatedConversation::new(self.output, turns, regions)?;
        Ok(AlignedOutput::new(recording.message_count, extent, conversation, alignment)?)
    }

    /// Appends `tokens` with the current supervision if they fit in the remaining context.
    fn append_tokens(&mut self, tokens: &[TokenId]) -> Result<(), RendererError> {
        self.validate_capacity(tokens.len())?;
        self.output.tokens.extend_from_slice(tokens);
        self.output.supervision.resize(self.output.tokens.len(), self.supervised);
        Ok(())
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

/// Origins and labels that a [`RenderedConversationBuilder`] records for [`Renderer::render_with_alignment`].
///
/// Regions can start and end inside the open fragment, whose tokens are unknown until it ends. Until then, a position
/// inside it is the number of tokens before the fragment plus the number of bytes before the position.
struct ConversationRecording {
    /// Number of messages in the conversation.
    message_count: usize,

    /// Messages that the tokens come from.
    origins: AlignmentBuilder,

    /// Messages that the bytes of the open fragment come from.
    fragment_origins: AlignmentBuilder,

    /// Indices of the messages in each turn.
    turns: Vec<Vec<usize>>,

    /// Ranges of tokens with the index of their turn in [`Self::turns`].
    turn_spans: Vec<(Range<usize>, usize)>,

    /// First token of the last turn since it started or resumed, or [`None`] if it ended.
    open_turn: Option<usize>,

    /// Ranges of tokens with their regions.
    regions: Vec<(Range<usize>, Region)>,

    /// Regions that ended after the last fragment. They can start and end inside the open fragment.
    closed_regions: Vec<(Range<usize>, Region)>,

    /// Region that has not ended with the position at which it starts, or [`None`] if there is none.
    open_region: Option<(usize, Region)>,
}

impl ConversationRecording {
    /// Encodes the open fragment `text`, whose first token will be at position `offset`, and moves the regions that
    /// start or end inside it to its tokens. A token at the edge of a region belongs to the region.
    fn encode_fragment(
        &mut self,
        tokenizer: &impl Tokenizer,
        text: &str,
        offset: usize,
    ) -> Result<EncodedFragment, RendererError> {
        let encoded = tokenizer.encode_with_alignment(text, SpecialTokenEncoding::Literal)?;
        let (tokens, alignment) = encoded.into_parts();
        let origins = take(&mut self.fragment_origins).build::<Messages, Bytes>(self.message_count, text.len())?;
        let origins = origins.then(&alignment)?;

        // Only the part of a region inside the text needs a lookup, so the cost of a region grows with its own length.
        let token_range = |range: Range<usize>| {
            let bytes = range.start.saturating_sub(offset)..range.end.saturating_sub(offset);
            let ranges = alignment.targets(from_ref(&bytes), Projection::Overlapping)?;
            let start = ranges.first().map_or(tokens.len(), |range| range.start);
            let end = ranges.last().map_or(0, |range| range.end);
            Ok::<_, AlignmentError>(Range {
                start: if range.start > offset { offset + start } else { range.start },
                end: if range.end > offset { offset + end } else { range.end },
            })
        };

        if let Some((start, _)) = &mut self.open_region {
            *start = token_range(*start..offset + text.len())?.start;
        }
        for (range, region) in self.closed_regions.drain(..) {
            let range = token_range(range)?;
            if !range.is_empty() {
                self.regions.push((range, region));
            }
        }

        Ok(EncodedFragment { tokens, alignment: Some(origins) })
    }
}

/// Finds a reserved token, rejecting ordinary vocabulary entries that merely have the same spelling.
fn special_token(tokenizer: &impl Tokenizer, token: &str) -> Result<TokenId, RendererError> {
    tokenizer
        .token_id(token)
        .filter(|id| is_special_token(tokenizer, *id))
        .ok_or_else(|| RendererError::MissingSpecialToken { token: token.to_string() })
}

/// Returns whether `token` is a special token of `tokenizer`, whose text decoding can therefore skip. Returns `false`
/// for unknown identifiers.
fn is_special_token(tokenizer: &impl Tokenizer, token: TokenId) -> bool {
    let is_empty = |special_tokens| tokenizer.decode(&[token], special_tokens).map(|text| text.is_empty());
    is_empty(SpecialTokenDecoding::Skip) == Ok(true) && is_empty(SpecialTokenDecoding::Keep) == Ok(false)
}

/// Returns a description of `token` for error messages.
fn describe_token(tokenizer: &impl Tokenizer, token: TokenId) -> String {
    match tokenizer.token(token) {
        Some(text) => format!("`{text}`"),
        None => format!("identifier `{token}`"),
    }
}

/// Returns the content of `result` for `format`, the name of a format that represents neither failed nor JSON results.
fn content_output<'o>(result: &'o ToolResult, format: &str) -> Result<&'o [ContentPart], RendererError> {
    if result.is_error() {
        return Err(unsupported(format, "failed tool results"));
    }

    match result.output() {
        ToolOutput::Content(content) => Ok(content),
        ToolOutput::Json(_) => Err(unsupported(format, "JSON tool results")),
    }
}

/// Returns the text of `content`, or an error if it is media, which `format` cannot represent.
fn require_text<'c>(content: &'c ContentPart, format: &str) -> Result<&'c str, RendererError> {
    match content {
        ContentPart::Text(text) => Ok(text),
        ContentPart::Image { .. }
        | ContentPart::ImageGrid { .. }
        | ContentPart::Audio { .. }
        | ContentPart::Video { .. } => {
            Err(RendererError::InvalidConversation { message: format!("the {format} renderer accepts only text") })
        }
    }
}

/// Returns the error for a conversation with `feature` (e.g., `commentary`), which `format` cannot represent.
fn unsupported(format: &str, feature: &str) -> RendererError {
    RendererError::InvalidConversation { message: format!("the {format} format has no {feature}") }
}

#[cfg(test)]
mod tests {
    use std::fmt::Debug;
    use std::iter::{once, repeat_n};
    use std::ops::Deref;
    use std::slice::from_ref;
    use std::sync::LazyLock;

    use pretty_assertions::assert_eq;
    use serde_json::{from_str, to_string};

    use crate::StreamingProcessor;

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
        fn vocabulary_size(&self) -> usize {
            self.tokens.len()
        }

        fn token_id(&self, token: &str) -> Option<TokenId> {
            self.tokens.iter().position(|candidate| candidate == token)
        }

        fn token(&self, id: TokenId) -> Option<&str> {
            self.tokens.get(id).map(String::as_str)
        }

        fn encode_with_alignment(
            &self,
            text: &str,
            special_tokens: SpecialTokenEncoding,
        ) -> Result<AlignedOutput<Bytes, Tokens, Vec<TokenId>>, TokenizerError> {
            let bytes = text.as_bytes();
            let mut builder = AlignmentBuilder::new();
            let mut tokens = Vec::new();
            let mut position = 0;
            while position < bytes.len() {
                let special_token = match special_tokens {
                    SpecialTokenEncoding::Parse => {
                        (256..self.tokens.len()).find(|id| bytes[position..].starts_with(self.tokens[*id].as_bytes()))
                    }
                    SpecialTokenEncoding::Literal => None,
                };
                let start = position;
                position += special_token.map_or(1, |id| self.tokens[id].len());
                builder.add_shared(start..position, tokens.len()..tokens.len() + 1);
                tokens.push(special_token.unwrap_or(TokenId::from(bytes[start])));
            }
            let alignment = builder.build(text.len(), tokens.len()).unwrap();
            Ok(AlignedOutput::new(text.len(), tokens.len(), tokens, alignment).unwrap())
        }

        /// Aligns the entire text with all tokens.
        fn decode_with_alignment(
            &self,
            tokens: &[TokenId],
            special_tokens: SpecialTokenDecoding,
        ) -> Result<AlignedOutput<Tokens, Bytes, String>, TokenizerError> {
            let mut bytes = Vec::new();
            for id in tokens {
                match *id {
                    0..256 => bytes.push(*id as u8),
                    _ if special_tokens == SpecialTokenDecoding::Skip && *id < self.tokens.len() => {}
                    _ => match self.tokens.get(*id) {
                        Some(token) => bytes.extend_from_slice(token.as_bytes()),
                        None => {
                            return Err(TokenizerError::Decoding { message: format!("unknown token identifier {id}") });
                        }
                    },
                }
            }

            let text = String::from_utf8_lossy(&bytes).into_owned();
            let mut builder = AlignmentBuilder::new();
            if !text.is_empty() {
                builder.add_shared(0..tokens.len(), 0..text.len());
            }
            let alignment = builder.build(tokens.len(), text.len()).unwrap();
            Ok(AlignedOutput::new(tokens.len(), text.len(), text, alignment).unwrap())
        }

        fn decoder(
            &self,
            special_tokens: SpecialTokenDecoding,
        ) -> impl StreamingProcessor<[TokenId], Output = String, Error = TokenizerError> + Send {
            TestDecoder { tokenizer: self, special_tokens, pending: Vec::new() }
        }
    }

    /// [`Renderer`] that ignores its input. Each of its functions returns a different result.
    struct TestRenderer;

    impl Renderer for TestRenderer {
        fn maximum_sequence_length(&self) -> usize {
            8
        }

        fn render(&self, _conversation: &Conversation) -> Result<RenderedConversation, RendererError> {
            RenderedConversation::new(vec![1], vec![false])
        }

        fn render_with_alignment(
            &self,
            conversation: &Conversation,
        ) -> Result<AlignedOutput<Messages, Tokens, AnnotatedConversation>, RendererError> {
            let tokenizer = TestTokenizer::new(&[]);
            let mut rendering = RenderedConversationBuilder::with_alignment(&tokenizer, 8, conversation);
            rendering.push_tokens(&[4])?;
            rendering.finish_with_alignment()
        }

        fn render_prompt(&self, _conversation: &Conversation) -> Result<RenderedConversation, RendererError> {
            RenderedConversation::new(vec![2], vec![false])
        }

        fn render_prompt_with_alignment(
            &self,
            conversation: &Conversation,
        ) -> Result<AlignedOutput<Messages, Tokens, AnnotatedConversation>, RendererError> {
            let tokenizer = TestTokenizer::new(&[]);
            let mut rendering = RenderedConversationBuilder::with_alignment(&tokenizer, 8, conversation);
            rendering.push_tokens(&[5])?;
            rendering.finish_with_alignment()
        }

        fn stop_tokens(&self) -> &[TokenId] {
            &[3]
        }

        fn parse(&self, _tokens: &[TokenId]) -> Result<Message, RendererError> {
            Ok(Message::text(Role::Assistant, "A"))
        }

        fn parse_with_regions(
            &self,
            _tokens: &[TokenId],
        ) -> Result<(Message, Annotations<Tokens, Region>), RendererError> {
            let regions = Annotations::new(1, [(0..1, Region::Part { message: 0, part: 0 })]).unwrap();
            Ok((Message::text(Role::Assistant, "B"), regions))
        }

        fn response_parser(&self, _prompt: &RenderedConversation) -> Result<ResponseParser<'_>, RendererError> {
            Err(RendererError::MalformedResponse { message: "C".to_string() })
        }
    }

    /// Checks that every function of `renderer` returns the result of a [`TestRenderer`].
    fn assert_forwarding(renderer: impl Renderer) {
        let conversation = Conversation::default();
        assert_eq!(renderer.maximum_sequence_length(), 8);
        assert_eq!(renderer.render(&conversation).unwrap().tokens(), &[1]);
        assert_eq!(renderer.render_prompt(&conversation).unwrap().tokens(), &[2]);
        assert_eq!(renderer.stop_tokens(), &[3]);
        let (message, regions) = renderer.parse_with_regions(&[]).unwrap();
        assert_eq!(message, Message::text(Role::Assistant, "B"));
        assert_eq!(regions.entries(), &[(0..1, Region::Part { message: 0, part: 0 })]);
        assert_eq!(renderer.parse(&[]), Ok(Message::text(Role::Assistant, "A")));
        assert!(matches!(
            renderer.response_parser(&RenderedConversation::default()),
            Err(RendererError::MalformedResponse { message }) if message == "C",
        ));
        let aligned = renderer.render_with_alignment(&conversation).unwrap();
        assert_eq!(aligned.output().rendered().tokens(), &[4]);
        let aligned = renderer.render_prompt_with_alignment(&conversation).unwrap();
        assert_eq!(aligned.output().rendered().tokens(), &[5]);
    }

    /// [`Renderer`] that also renders with an alignment and checks that the conversation or error is the same. It also
    /// parses every response one token at a time and checks that the events or the error are the same. The tests of
    /// every format use it, so their expected results cover these functions.
    pub(super) struct CheckedRenderer<R>(pub(super) R);

    impl<R> Deref for CheckedRenderer<R> {
        type Target = R;

        fn deref(&self) -> &R {
            &self.0
        }
    }

    impl<R: Renderer> Renderer for CheckedRenderer<R> {
        fn maximum_sequence_length(&self) -> usize {
            self.0.maximum_sequence_length()
        }

        #[track_caller]
        fn render(&self, conversation: &Conversation) -> Result<RenderedConversation, RendererError> {
            let rendered = self.0.render(conversation);
            let aligned = self.0.render_with_alignment(conversation);
            assert_eq!(aligned.map(|output| output.into_parts().0.into_rendered()), rendered);
            rendered
        }

        fn render_with_alignment(
            &self,
            conversation: &Conversation,
        ) -> Result<AlignedOutput<Messages, Tokens, AnnotatedConversation>, RendererError> {
            self.0.render_with_alignment(conversation)
        }

        #[track_caller]
        fn render_prompt(&self, conversation: &Conversation) -> Result<RenderedConversation, RendererError> {
            let rendered = self.0.render_prompt(conversation);
            let aligned = self.0.render_prompt_with_alignment(conversation);
            assert_eq!(aligned.map(|output| output.into_parts().0.into_rendered()), rendered);
            rendered
        }

        fn render_prompt_with_alignment(
            &self,
            conversation: &Conversation,
        ) -> Result<AlignedOutput<Messages, Tokens, AnnotatedConversation>, RendererError> {
            self.0.render_prompt_with_alignment(conversation)
        }

        fn stop_tokens(&self) -> &[TokenId] {
            self.0.stop_tokens()
        }

        fn parse_with_regions(
            &self,
            tokens: &[TokenId],
        ) -> Result<(Message, Annotations<Tokens, Region>), RendererError> {
            let parser = || self.0.response_parser(&RenderedConversation::default()).unwrap();
            let events = parse_chunks(parser(), &[tokens]);
            let chunks = tokens.chunks(1).chain([[].as_slice()]).collect::<Vec<_>>();
            assert_eq!(parse_chunks(parser(), &chunks), events);
            match (parser().parse(tokens), events) {
                (Ok((message, _)), Ok(events)) => assert_eq!(final_message(&events).with_is_complete(true), message),
                (Ok(_), Err(error)) => panic!("the stream should not fail: {error}"),

                // The stream of a response that stops early ends with an incomplete message instead of an error.
                (Err(_), Ok(events)) => assert!(!final_message(&events).is_complete()),
                (Err(error), Err(stream_error)) => assert_eq!(stream_error, error),
            }
            self.0.parse_with_regions(tokens)
        }

        fn response_parser(&self, prompt: &RenderedConversation) -> Result<ResponseParser<'_>, RendererError> {
            self.0.response_parser(prompt)
        }
    }

    /// [`StreamingProcessor`] that decodes the tokens of a [`TestTokenizer`] as soon as they form complete characters.
    struct TestDecoder<'o> {
        /// Tokenizer that decodes the tokens.
        tokenizer: &'o TestTokenizer,

        /// Whether to decode or omit special tokens.
        special_tokens: SpecialTokenDecoding,

        /// Tokens that are not decoded yet.
        pending: Vec<TokenId>,
    }

    impl StreamingProcessor<[TokenId]> for TestDecoder<'_> {
        type Output = String;
        type Error = TokenizerError;

        fn process(&mut self, tokens: &[TokenId]) -> Result<String, TokenizerError> {
            self.pending.extend_from_slice(tokens);
            let mut count = self.pending.len();
            loop {
                let text = self.tokenizer.decode(&self.pending[..count], self.special_tokens)?;
                if !text.ends_with('\u{fffd}') {
                    self.pending.drain(..count);
                    return Ok(text);
                }
                count -= 1;
            }
        }

        fn finish(mut self, tokens: &[TokenId]) -> Result<String, TokenizerError> {
            self.pending.extend_from_slice(tokens);
            self.tokenizer.decode(&self.pending, self.special_tokens)
        }
    }

    /// Returns the events of `parser` for `chunks` and the end of the response. Adjacent deltas are joined because the
    /// chunks determine how the text is divided.
    pub(super) fn parse_chunks<C: ?Sized>(
        mut parser: impl StreamingProcessor<C, Output = Vec<ResponseEvent>, Error = RendererError>,
        chunks: &[&C],
    ) -> Result<Vec<ResponseEvent>, RendererError> {
        let (last, chunks) = chunks.split_last().expect("there should be at least one chunk");
        let mut events = Vec::new();
        for chunk in chunks {
            events.extend(parser.process(chunk)?);
        }
        events.extend(parser.finish(last)?);

        let mut joined = Vec::<ResponseEvent>::new();
        for event in events {
            match (joined.last_mut(), event) {
                (Some(ResponseEvent::Delta { text, .. }), ResponseEvent::Delta { text: next, .. }) => {
                    text.push_str(&next);
                }
                (_, event) => joined.push(event),
            }
        }
        Ok(joined)
    }

    /// Returns the message at the end of `events`, the events of an entire response.
    pub(super) fn final_message(events: &[ResponseEvent]) -> Message {
        let Some(ResponseEvent::End { message }) = events.last() else { panic!("the response should end") };
        message.clone()
    }

    /// Returns the tokens of `text`, in which `tokenizer` parses special token strings.
    pub(super) fn tokens(tokenizer: &impl Tokenizer, text: &str) -> Vec<TokenId> {
        tokenizer.encode(text, SpecialTokenEncoding::Parse).unwrap()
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

    /// Checks which messages each token in `aligned` comes from. Each entry in `expected` pairs the text of a run of
    /// tokens with the indices of their source messages. Generated tokens have no source messages.
    #[track_caller]
    pub(super) fn assert_origins(
        tokenizer: &impl Tokenizer,
        aligned: &AlignedOutput<Messages, Tokens, AnnotatedConversation>,
        expected: &[(&str, &[usize])],
    ) {
        let mut runs = Vec::<(Vec<TokenId>, Vec<usize>)>::new();
        for (position, &token) in aligned.output().rendered().tokens().iter().enumerate() {
            let messages = aligned.alignment().sources(from_ref(&(position..position + 1))).unwrap();
            let messages = messages.into_iter().flatten().collect::<Vec<_>>();
            assert!(!messages.is_empty() || aligned.alignment().has_generated_part(position).unwrap());
            match runs.last_mut().filter(|(_, last)| *last == messages) {
                Some((tokens, _)) => tokens.push(token),
                None => runs.push((vec![token], messages)),
            }
        }

        let runs = runs
            .iter()
            .map(|(tokens, messages)| {
                (tokenizer.decode(tokens, SpecialTokenDecoding::Keep).unwrap(), messages.as_slice())
            })
            .collect::<Vec<_>>();
        let expected = expected.iter().map(|(text, messages)| (text.to_string(), *messages)).collect::<Vec<_>>();
        assert_eq!(runs, expected);
    }

    /// Checks that the entries of `annotations`, which are for the tokens of `rendered`, have the labels in `expected`,
    /// each paired with the text of its tokens.
    #[track_caller]
    pub(super) fn assert_labels<A: Clone + Debug + PartialEq>(
        tokenizer: &impl Tokenizer,
        rendered: &RenderedConversation,
        annotations: &Annotations<Tokens, A>,
        expected: &[(&str, A)],
    ) {
        let labels = annotations
            .entries()
            .iter()
            .map(|(range, label)| {
                let tokens = &rendered.tokens()[range.clone()];
                (tokenizer.decode(tokens, SpecialTokenDecoding::Keep).unwrap(), label.clone())
            })
            .collect::<Vec<_>>();
        let expected = expected.iter().map(|(text, label)| (text.to_string(), label.clone())).collect::<Vec<_>>();
        assert_eq!(labels, expected);
    }

    /// Checks that a response to `conversation` that starts with the parts of `message` is the prompt for
    /// `conversation` followed by the supervised tokens of `expected`, in which `tokenizer` parses special token
    /// strings, that the model continues it right after these tokens, and that a parser for the prompt contains them.
    #[track_caller]
    pub(super) fn assert_continued(
        renderer: &impl Renderer,
        tokenizer: &impl Tokenizer,
        conversation: &Conversation,
        message: Message,
        expected: &str,
    ) {
        let prompt = renderer.render_prompt(conversation).unwrap();
        let expected = tokens(tokenizer, expected);
        let expected_supervision = [prompt.supervision(), &vec![true; expected.len()]].concat();

        let continued = conversation.clone().with_message(message.with_is_complete(false));
        let rendered = renderer.render(&continued).unwrap();
        assert_eq!(rendered.tokens(), [prompt.tokens(), &expected].concat());
        assert_eq!(rendered.supervision(), expected_supervision);
        assert_eq!(
            final_message(&renderer.response_parser(&rendered).unwrap().finish(&[]).unwrap()),
            final_message(&renderer.response_parser(&prompt).unwrap().finish(&expected).unwrap()),
        );
        assert_eq!(renderer.render_prompt(&continued).unwrap(), rendered);

        // An interrupted sample after an authored prefix still belongs to this message. Only the new tokens
        // contribute to the rollout, even when all of the authored tokens are supervised.
        let suffix = tokens(tokenizer, "Hi");
        let mut response = RecordedResponse::from_prompts(&prompt, &rendered, suffix[..1].to_vec()).unwrap();
        for end in 1..=suffix.len() {
            let reply = Message::new(Role::Assistant).with_recorded_response(response.clone()).with_is_complete(false);
            let resumed = conversation.clone().with_message(reply);
            let aligned = renderer.render_prompt_with_alignment(&resumed).unwrap();
            let replay = aligned.output().rendered();
            assert_eq!(&renderer.render_prompt(&resumed).unwrap(), replay);
            assert_sampled_response(replay, &rendered, &suffix[..end], rendered.sampled_spans().len());
            assert_eq!(&replay.supervision()[..rendered.tokens().len()], rendered.supervision());
            assert_eq!(replay.tokens().len(), rendered.tokens().len() + end);

            let index = conversation.messages().len();
            let range = prompt.tokens().len()..replay.tokens().len();
            assert_eq!(aligned.alignment().sources(from_ref(&range)).unwrap(), vec![index..index + 1]);

            if end < suffix.len() {
                response.append_sampled_tokens(&suffix[end..end + 1]);
            }
        }
    }

    /// Checks that a prompt for `conversation` can resume `response`, whose last token is a stop token, after each of
    /// the tokens before it, and that a parser for that prompt returns the entire message.
    #[track_caller]
    pub(super) fn assert_resumed(renderer: &impl Renderer, conversation: &Conversation, response: &[TokenId]) {
        let prompt = renderer.render_prompt(conversation).unwrap();
        let (expected, _) = renderer.response_parser(&prompt).unwrap().parse(response).unwrap();
        for end in 1..response.len() {
            let sampled = response[..end].to_vec();
            let message = Message::new(Role::Assistant).with_sampled_tokens(sampled.clone()).with_is_complete(false);
            let resumed = renderer.render_prompt(&conversation.clone().with_message(message)).unwrap();
            assert_eq!(resumed.tokens(), [prompt.tokens(), &sampled].concat());
            assert_eq!(resumed.supervision(), [prompt.supervision(), &vec![true; end]].concat());
            assert_eq!(resumed.sampled_spans(), from_ref(&(prompt.tokens().len()..resumed.tokens().len())));

            let (message, regions) = renderer.response_parser(&resumed).unwrap().parse(&response[end..]).unwrap();
            assert_eq!(message, expected);
            assert_eq!(regions.extent(), response.len() - end);
        }
    }

    /// Checks that parsing `response` returns the events for `message` for any division into two chunks and for the
    /// smallest possible chunks, of tokens and of text. Also checks that the message is incomplete if the response
    /// stops early and that errors do not contain what the model wrote.
    ///
    /// # Parameters
    ///
    ///   - `tokenizer`: Tokenizer of the format, which parses special token strings in `response`.
    ///   - `format`: State machine in its state at the start of the response.
    ///   - `response`: Response that ends with a stop token. All names and texts that the model chose contain `q` or
    ///     `é`, which no error message contains.
    ///   - `message`: Message of the response.
    ///   - `call_events`: Events between the start and the end of each tool call.
    #[track_caller]
    pub(super) fn assert_streamed(
        tokenizer: &impl Tokenizer,
        format: impl ResponseFormat + Clone,
        response: &str,
        message: &Message,
        call_events: &[ResponseEvent],
    ) {
        let mut expected = Vec::new();
        for part in message.parts() {
            let (kind, text) = match part {
                MessagePart::Content(ContentPart::Text(text)) => (ResponsePartKind::Text, text.as_str()),
                MessagePart::Commentary(text) => (ResponsePartKind::Commentary, text.as_str()),
                MessagePart::Reasoning(text) => (ResponsePartKind::Reasoning, text.as_str()),
                _ => (ResponsePartKind::ToolCall, ""),
            };
            expected.push(ResponseEvent::PartStart { kind });
            if kind == ResponsePartKind::ToolCall {
                expected.extend_from_slice(call_events);
            } else if !text.is_empty() {
                expected.push(ResponseEvent::Delta { kind, text: text.to_string() });
            }
            expected.push(ResponseEvent::PartEnd { part: part.clone() });
        }
        expected.push(ResponseEvent::End { message: message.clone() });

        let tokens = tokens(tokenizer, response);
        let token_parser = || ResponseParser::new(tokenizer, format.clone(), &[]).unwrap();
        assert_eq!(parse_chunks(token_parser(), &tokens.chunks(1).collect::<Vec<_>>()).unwrap(), expected);
        for end in 0..=tokens.len() {
            assert_eq!(parse_chunks(token_parser(), &[&tokens[..end], &tokens[end..]]).unwrap(), expected);
        }

        let text_parser = || ResponseTextParser::new(format.clone());
        let boundaries = (0..=response.len()).filter(|index| response.is_char_boundary(*index)).collect::<Vec<_>>();
        let characters = boundaries.windows(2).map(|range| &response[range[0]..range[1]]).collect::<Vec<_>>();
        assert_eq!(parse_chunks(text_parser(), &characters).unwrap(), expected);
        for &end in &boundaries {
            assert_eq!(parse_chunks(text_parser(), &[&response[..end], &response[end..]]).unwrap(), expected);
        }

        // Only the part in which the response stops can differ from the one in the entire message.
        let (_, tokens_before_stop) = tokens.split_last().unwrap();
        let token_events =
            (0..=tokens_before_stop.len()).map(|end| parse_chunks(token_parser(), &[&tokens_before_stop[..end]]));
        let text_events = boundaries[..boundaries.len() - 1]
            .iter()
            .map(|end| parse_chunks(text_parser(), &[&response[..*end]]));
        for events in token_events.chain(text_events) {
            let partial = final_message(&events.unwrap());
            assert!(!partial.is_complete());
            let finished_count = partial.parts().len().saturating_sub(1).min(message.parts().len());
            assert_eq!(partial.parts()[..finished_count], message.parts()[..finished_count]);
        }

        // Replace each token with every special token and with a letter.
        for position in 0..tokens.len() {
            for replacement in (256..tokenizer.vocabulary_size()).chain([TokenId::from(b'q')]) {
                let mut tokens = tokens.clone();
                tokens[position] = replacement;
                if let Err(error) = token_parser().parse(&tokens) {
                    assert!(!error.to_string().contains(['q', 'é']), "{error}");
                }
            }
        }
    }

    /// Checks that parsing the supervised tokens of the rendered `message` returns that message and labels the tokens
    /// like the renderer does, with and without the final stop token.
    #[track_caller]
    pub(super) fn assert_parsed_regions(renderer: &impl Renderer, message: &Message) {
        let conversation = Conversation::new(vec![message.clone()]);
        let (conversation, _) = renderer.render_with_alignment(&conversation).unwrap().into_parts();
        let sampled = supervised_tokens(conversation.rendered());
        assert!(renderer.stop_tokens().contains(sampled.last().unwrap()));
        assert!(!conversation.regions().entries().is_empty());
        for tokens in [sampled.as_slice(), &sampled[..sampled.len() - 1]] {
            // Express the labels in terms of the supervised tokens, since the prompt supplies the others.
            let supervision = conversation.rendered().supervision();
            let position = |boundary: usize| {
                supervision[..boundary].iter().filter(|supervised| **supervised).count().min(tokens.len())
            };
            let expected = conversation.regions().entries().iter();
            let expected = expected
                .map(|(range, region)| (position(range.start)..position(range.end), *region))
                .filter(|(range, _)| !range.is_empty())
                .collect::<Vec<_>>();

            let (parsed, regions) = renderer.parse_with_regions(tokens).unwrap();
            assert_eq!(&parsed, message);
            assert_eq!(regions.extent(), tokens.len());
            assert_eq!(regions.entries(), &expected);
        }
    }

    /// Checks the regions that parsing `text` returns against `expected`, which has the text of each region.
    #[track_caller]
    pub(super) fn assert_response_regions(
        renderer: &impl Renderer,
        tokenizer: &impl Tokenizer,
        text: &str,
        expected: &[(&str, Region)],
    ) {
        let tokens = tokens(tokenizer, text);
        let (_, regions) = renderer.parse_with_regions(&tokens).unwrap();
        let supervision = vec![true; tokens.len()];
        assert_labels(tokenizer, &RenderedConversation::new(tokens, supervision).unwrap(), &regions, expected);
    }

    /// Returns a conversation of two tokens, which form a turn. The second token is a region.
    fn annotated_conversation() -> AnnotatedConversation {
        let rendered = RenderedConversation::new(vec![1, 2], vec![false, true]).unwrap();
        let turns = Annotations::new(2, [(0..2, Turn::new(0, vec![0]))]).unwrap();
        let regions = Annotations::new(2, [(1..2, Region::Part { message: 0, part: 0 })]).unwrap();
        AnnotatedConversation::new(rendered, turns, regions).unwrap()
    }

    /// Returns an object [`JsonValue`] with `entries`.
    pub(super) fn object(entries: Vec<(&str, JsonValue)>) -> JsonValue {
        JsonValue::Object(entries.into_iter().map(|(key, value)| (key.to_string(), value)).collect())
    }

    #[test]
    fn test_renderer_provided_functions() {
        /// [`Renderer`] that implements only the required functions, with those of a [`TestRenderer`].
        struct RequiredRenderer;

        impl Renderer for RequiredRenderer {
            fn maximum_sequence_length(&self) -> usize {
                TestRenderer.maximum_sequence_length()
            }

            fn render_with_alignment(
                &self,
                conversation: &Conversation,
            ) -> Result<AlignedOutput<Messages, Tokens, AnnotatedConversation>, RendererError> {
                TestRenderer.render_with_alignment(conversation)
            }

            fn render_prompt_with_alignment(
                &self,
                conversation: &Conversation,
            ) -> Result<AlignedOutput<Messages, Tokens, AnnotatedConversation>, RendererError> {
                TestRenderer.render_prompt_with_alignment(conversation)
            }

            fn stop_tokens(&self) -> &[TokenId] {
                TestRenderer.stop_tokens()
            }

            fn response_parser(&self, prompt: &RenderedConversation) -> Result<ResponseParser<'_>, RendererError> {
                static TOKENIZER: LazyLock<TestTokenizer> = LazyLock::new(|| TestTokenizer::new(&["</s>"]));
                ResponseParser::new(&*TOKENIZER, Mistral5ResponseFormat::default(), prompt.tokens())
            }
        }

        let conversation = Conversation::default();
        assert_eq!(RequiredRenderer.render(&conversation).unwrap().tokens(), &[4]);
        assert_eq!(RequiredRenderer.render_prompt(&conversation).unwrap().tokens(), &[5]);
        assert_eq!(RequiredRenderer.parse(&[72, 256]), Ok(Message::text(Role::Assistant, "H")));
        let (_, regions) = RequiredRenderer.parse_with_regions(&[72, 256]).unwrap();
        assert_eq!(regions.entries(), &[(0..1, Region::Part { message: 0, part: 0 })]);
    }

    #[test]
    fn test_renderer_conversation_processor() {
        let aligned = TestRenderer.conversation_processor().process_with_alignment(&Conversation::default()).unwrap();
        assert_eq!(aligned.output().rendered().tokens(), &[4]);
    }

    #[test]
    fn test_renderer_prompt_processor() {
        let aligned = TestRenderer.prompt_processor().process_with_alignment(&Conversation::default()).unwrap();
        assert_eq!(aligned.output().rendered().tokens(), &[5]);
    }

    #[test]
    fn test_renderer_for_pointer() {
        assert_forwarding(&TestRenderer as &dyn Renderer);
        assert_forwarding(Box::new(TestRenderer) as Box<dyn Renderer>);
        assert_forwarding(Rc::new(TestRenderer) as Rc<dyn Renderer>);
        assert_forwarding(Arc::new(TestRenderer) as Arc<dyn Renderer>);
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
    fn test_rendered_conversation_with_image_groups() {
        let rendered = RenderedConversation::new(vec![1; 8], vec![false; 8]).unwrap();
        let grouped = rendered.clone().with_image_groups(vec![vec![0..2, 3..5], vec![6..7, 7..8]]).unwrap();
        assert_eq!(grouped.image_spans(), &[0..2, 3..5, 6..7, 7..8]);
        assert_eq!(grouped.image_groups().len(), 2);

        // Replacing the spans resets the grouping, including for a list of contiguous images.
        let spans = vec![0..2, 3..5];
        let flat = grouped.with_image_spans(spans.clone()).unwrap();
        assert_eq!(flat.image_groups().len(), 2);
        let groups = spans.into_iter().map(|span| vec![span]).collect();
        assert_eq!(rendered.clone().with_image_groups(groups), Ok(flat));
        assert_eq!(
            rendered.clone().with_image_groups(vec![Vec::new()]),
            Err(RendererError::InvalidRenderedConversation {
                message: "image 0 must have at least one span".to_string(),
            }),
        );
        assert!(matches!(
            rendered.with_image_groups(vec![vec![0..2, 3..5], vec![4..6, 7..8]]),
            Err(RendererError::InvalidRenderedConversation { message })
                if message == "expected a non-empty image span within `5..8`, got `4..6`",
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
    fn test_rendered_conversation_image_groups() {
        let rendered = RenderedConversation::new(vec![1; 10], vec![false; 10]).unwrap();
        assert_eq!(rendered.image_groups().len(), 0);

        let groups = vec![vec![0..1], vec![2..4, 5..7], vec![8..10]];
        let rendered = rendered.with_image_groups(groups.clone()).unwrap();
        assert!(rendered.image_groups().eq(groups));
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
    fn test_rendered_conversation_continued_tokens() {
        let rendered = RenderedConversation::new(vec![1, 2, 3, 2, 4], vec![true, false, true, true, true]).unwrap();
        assert_eq!(rendered.continued_tokens(&[]), &[3, 2, 4]);
        assert_eq!(rendered.continued_tokens(&[1, 2]), &[4]);

        // A prompt for a new response ends with context, and an empty one has no tokens.
        let rendered = RenderedConversation::new(vec![1, 2], vec![true, false]).unwrap();
        assert!(rendered.continued_tokens(&[]).is_empty());
        assert!(RenderedConversation::default().continued_tokens(&[]).is_empty());
    }

    #[test]
    fn test_annotated_conversation_new() {
        let AnnotatedConversation { rendered, turns, regions } = annotated_conversation();
        assert!(matches!(
            AnnotatedConversation::new(rendered.clone(), Annotations::new(3, []).unwrap(), regions),
            Err(RendererError::InvalidRenderedConversation { message })
                if message == "the extent `3` of the turns differs from token count `2`",
        ));
        assert!(matches!(
            AnnotatedConversation::new(rendered, turns, Annotations::new(1, []).unwrap()),
            Err(RendererError::InvalidRenderedConversation { message })
                if message == "the extent `1` of the regions differs from token count `2`",
        ));
    }

    #[test]
    fn test_annotated_conversation_rendered() {
        assert_eq!(annotated_conversation().rendered().tokens(), &[1, 2]);
    }

    #[test]
    fn test_annotated_conversation_turns() {
        assert_eq!(annotated_conversation().turns().entries(), &[(0..2, Turn::new(0, vec![0]))]);
    }

    #[test]
    fn test_annotated_conversation_regions() {
        let region = Region::Part { message: 0, part: 0 };
        assert_eq!(annotated_conversation().regions().entries(), &[(1..2, region)]);
    }

    #[test]
    fn test_annotated_conversation_into_rendered() {
        assert_eq!(annotated_conversation().into_rendered().supervision(), &[false, true]);
    }

    #[test]
    fn test_annotated_conversation_serialization() {
        // The labels of a rendered data set can be stored next to its tokens.
        let turns = Annotations::<Tokens, _>::new(3, [(0..3, Turn::new(0, vec![1, 2]))]).unwrap();
        assert_eq!(from_str::<Annotations<Tokens, Turn>>(&to_string(&turns).unwrap()).unwrap(), turns);
        let regions = [(0..1, Region::Part { message: 1, part: 0 }), (1..3, Region::GenerationPrefix)];
        let regions = Annotations::<Tokens, _>::new(3, regions).unwrap();
        assert_eq!(from_str::<Annotations<Tokens, Region>>(&to_string(&regions).unwrap()).unwrap(), regions);
    }

    #[test]
    fn test_turn_index() {
        assert_eq!(Turn::new(3, vec![4, 5]).index(), 3);
    }

    #[test]
    fn test_turn_messages() {
        assert_eq!(Turn::new(3, vec![4, 5]).messages(), &[4, 5]);
    }

    #[test]
    fn test_rendered_conversation_builder_with_alignment() {
        let tokenizer = TestTokenizer::new(&["<s>", "</s>"]);
        let conversation = Conversation::new(vec![Message::new(Role::User); 3]);
        let mut rendering = RenderedConversationBuilder::with_alignment(&tokenizer, 64, &conversation);

        // A region can start and end inside a fragment, and the fragment has the origins of all its texts. A region
        // that starts at the end of a fragment does not contain its last token.
        rendering.begin_turn();
        rendering.add_message(1);
        rendering.push_tokens(&[256]).unwrap();
        rendering.push_text("a:", None);
        rendering.push_part("bc", 1, 0);
        rendering.push_text("d", None);
        rendering.begin_region(Region::Part { message: 0, part: 0 });
        rendering.push_tokens(&[257]).unwrap();
        rendering.push_text("e", Some(0));
        rendering.end_region();
        rendering.push_part("", 0, 1);
        rendering.push_text("f", None);
        rendering.push_media(MediaKind::Image, 7, 2, 2).unwrap();
        rendering.end_turn();

        // Text between turns belongs to neither, and a turn without tokens has an index but no range.
        rendering.push_text("-", None);
        rendering.end_fragment().unwrap();
        rendering.begin_turn();

        // An encoded fragment keeps its origins wherever it is used.
        rendering.push_text("g", Some(0));
        rendering.push_text("h", Some(1));
        let fragment = rendering.encode_fragment().unwrap();
        rendering.begin_turn();
        rendering.push_fragment(&fragment).unwrap();
        rendering.push_tokens(&[257]).unwrap();
        rendering.push_fragment(&fragment).unwrap();
        rendering.end_turn();

        // A turn can continue after it ended. The stop token of a sampled response comes from its message.
        rendering.push_text("-", None);
        rendering.end_fragment().unwrap();
        rendering.resume_turn();
        rendering.add_message(2);
        assert_eq!(
            rendering.push_recorded_response(&RecordedResponse::new(vec![105, 257]), &[257], 2, true),
            Ok(Some(257))
        );
        rendering.begin_region(Region::Setting);
        rendering.end_region();
        rendering.push_text("j", None);

        let aligned = rendering.finish_with_alignment().unwrap();
        assert_origins(
            &tokenizer,
            &aligned,
            &[
                ("<s>a:", &[]),
                ("bc", &[1]),
                ("d</s>", &[]),
                ("e", &[0]),
                ("f", &[]),
                ("\u{7}\u{7}", &[2]),
                ("-", &[]),
                ("g", &[0]),
                ("h", &[1]),
                ("</s>", &[]),
                ("g", &[0]),
                ("h", &[1]),
                ("-", &[]),
                ("i</s>", &[2]),
                ("j", &[]),
            ],
        );
        assert_labels(
            &tokenizer,
            aligned.output().rendered(),
            aligned.output().turns(),
            &[
                ("<s>a:bcd</s>ef\u{7}\u{7}", Turn::new(0, vec![1])),
                ("gh</s>gh", Turn::new(2, vec![2])),
                ("i</s>j", Turn::new(2, vec![2])),
            ],
        );
        assert_labels(
            &tokenizer,
            aligned.output().rendered(),
            aligned.output().regions(),
            &[("bc", Region::Part { message: 1, part: 0 }), ("</s>e", Region::Part { message: 0, part: 0 })],
        );
    }

    #[test]
    fn test_rendered_conversation_builder_with_alignment_errors() {
        /// [`Tokenizer`] that encodes `abc` instead of its input.
        struct MisalignedTokenizer(TestTokenizer);

        impl Tokenizer for MisalignedTokenizer {
            fn vocabulary_size(&self) -> usize {
                self.0.vocabulary_size()
            }

            fn token_id(&self, token: &str) -> Option<TokenId> {
                self.0.token_id(token)
            }

            fn token(&self, id: TokenId) -> Option<&str> {
                self.0.token(id)
            }

            fn encode_with_alignment(
                &self,
                _text: &str,
                special_tokens: SpecialTokenEncoding,
            ) -> Result<AlignedOutput<Bytes, Tokens, Vec<TokenId>>, TokenizerError> {
                self.0.encode_with_alignment("abc", special_tokens)
            }

            fn decode_with_alignment(
                &self,
                tokens: &[TokenId],
                special_tokens: SpecialTokenDecoding,
            ) -> Result<AlignedOutput<Tokens, Bytes, String>, TokenizerError> {
                self.0.decode_with_alignment(tokens, special_tokens)
            }
        }

        let tokenizer = MisalignedTokenizer(TestTokenizer::new(&[]));
        let conversation = Conversation::new(vec![Message::new(Role::User)]);
        let mut rendering = RenderedConversationBuilder::with_alignment(&tokenizer, 64, &conversation);
        rendering.push_text("ab", Some(0));
        let error = rendering.end_fragment().unwrap_err();
        assert_eq!(error, RendererError::Alignment(AlignmentError::ExtentMismatch { expected: 2, actual: 3 }));
        assert_eq!(
            error.to_string(),
            "the tokenizer reported an invalid alignment: expected an alignment for a sequence of extent 2 but got 3",
        );
    }

    #[test]
    fn test_rendered_conversation_builder_set_supervised() {
        let tokenizer = TestTokenizer::new(&[]);
        let mut rendering = RenderedConversationBuilder::new(&tokenizer, 8);

        // Text keeps the supervision with which it was added, even if the supervision changes before its fragment ends.
        rendering.push_text("a", None);
        rendering.set_supervised(true).unwrap();
        rendering.push_text("b", None);

        // Without a change, the text before and after the call stays in one fragment.
        rendering.set_supervised(true).unwrap();
        rendering.push_text("c", None);
        assert_eq!(rendering.fragment, "bc");
        rendering.set_supervised(false).unwrap();
        rendering.push_text("d", None);
        assert_eq!(
            rendering.finish(),
            RenderedConversation::new(vec![97, 98, 99, 100], vec![false, true, true, false]),
        );
    }

    #[test]
    fn test_rendered_conversation_builder_push_tokens() {
        let tokenizer = TestTokenizer::new(&[]);
        let mut rendering = RenderedConversationBuilder::new(&tokenizer, 2);
        rendering.push_tokens(&[1]).unwrap();
        rendering.push_text("ab", None);
        assert!(matches!(
            rendering.end_fragment(),
            Err(RendererError::InvalidConversation { message })
                if message == "cannot append `2` tokens at position 1 for capacity `2`",
        ));

        // The rejected text left room for the last token.
        rendering.push_tokens(&[2]).unwrap();
        assert_eq!(rendering.finish().unwrap().tokens(), &[1, 2]);
    }

    #[test]
    fn test_rendered_conversation_builder_push_media() {
        let tokenizer = TestTokenizer::new(&[]);
        let mut rendering = RenderedConversationBuilder::new(&tokenizer, 6);
        rendering.set_supervised(true).unwrap();
        rendering.push_tokens(&[1]).unwrap();
        rendering.push_media(MediaKind::Image, 2, 1, 0).unwrap();
        rendering.push_media(MediaKind::Audio, 3, 2, 0).unwrap();
        rendering.push_media(MediaKind::Video, 4, 1, 0).unwrap();

        // Empty spans and spans past the capacity are rejected without changing the rendering.
        assert!(matches!(
            rendering.push_media(MediaKind::Image, 2, 0, 0),
            Err(RendererError::InvalidConversation { message })
                if message == "the media span at position 5 must not be empty",
        ));
        assert!(matches!(
            rendering.push_media(MediaKind::Image, 2, usize::MAX, 0),
            Err(RendererError::InvalidConversation { message })
                if message == format!("cannot append `{}` tokens at position 5 for capacity `6`", usize::MAX),
        ));

        // Media features are never supervised.
        let rendered = rendering.finish().unwrap();
        assert_eq!(rendered.tokens(), &[1, 2, 3, 3, 4]);
        assert_eq!(rendered.supervision(), &[true, false, false, false, false]);
        assert_eq!(rendered.image_spans(), from_ref(&(1..2)));
        assert_eq!(rendered.audio_spans(), from_ref(&(2..4)));
        assert_eq!(rendered.video_spans(), from_ref(&(4..5)));
    }

    #[test]
    fn test_rendered_conversation_builder_push_image_grid() {
        let tokenizer = TestTokenizer::new(&[]);
        let mut rendering = RenderedConversationBuilder::new(&tokenizer, 10);
        rendering.set_supervised(true).unwrap();
        rendering.push_media(MediaKind::Image, 1, 1, 0).unwrap();

        // Check both the row width and the product before reserving any placeholders.
        for (rows, columns, expected) in [
            (1, 0, "image grids must have non-zero rows and columns"),
            (0, 1, "image grids must have non-zero rows and columns"),
            (1, usize::MAX, "the image grid token count overflows usize"),
            (usize::MAX, 1, "the image grid token count overflows usize"),
            (2, 4, "cannot append `10` tokens at position 1 for capacity `10`"),
        ] {
            assert_eq!(
                rendering.push_image_grid([2, 3, 4], rows, columns, 0),
                Err(RendererError::InvalidConversation { message: expected.to_string() }),
            );
        }

        rendering.push_image_grid([2, 3, 4], 2, 3, 0).unwrap();
        rendering.push_media(MediaKind::Image, 5, 1, 0).unwrap();
        let rendered = rendering.finish().unwrap();
        assert_eq!(rendered.tokens(), &[1, 2, 2, 2, 3, 2, 2, 2, 4, 5]);
        assert_eq!(rendered.supervision(), &[false; 10]);
        let spans = rendered.image_spans();
        assert_eq!(spans, &[0..1, 1..4, 5..8, 9..10]);
        assert!(rendered.image_groups().eq([&spans[..1], &spans[1..3], &spans[3..]]));

        // Replacing the features of the middle image must leave the two row markers and neighboring images intact.
        let mut tokens = rendered.tokens().to_vec();
        let rows = rendered.image_groups().nth(1).unwrap();
        for (position, feature) in rows.iter().cloned().flatten().zip(10..) {
            tokens[position] = feature;
        }
        assert_eq!(tokens, [1, 10, 11, 12, 3, 13, 14, 15, 4, 5]);
    }

    #[test]
    fn test_rendered_conversation_builder_push_recorded_response() {
        let tokenizer = TestTokenizer::new(&["</s>", "<eos>"]);
        let mut rendering = RenderedConversationBuilder::new(&tokenizer, 8);
        rendering.push_tokens(&[1]).unwrap();

        // The stop token that ends the sampled tokens is returned, and nothing if sampling ended before one.
        assert_eq!(
            rendering.push_recorded_response(&RecordedResponse::new(vec![2, 257]), &[256, 257], 1, true),
            Ok(Some(257))
        );
        assert_eq!(
            rendering.push_recorded_response(&RecordedResponse::new(vec![256]), &[256, 257], 3, true),
            Ok(Some(256))
        );
        assert_eq!(
            rendering.push_recorded_response(&RecordedResponse::new(vec![3, 4]), &[256, 257], 5, true),
            Ok(None)
        );

        // Empty tokens and a stop token before the last sampled token are rejected without changing the rendering.
        assert!(matches!(
            rendering.push_recorded_response(&RecordedResponse::new(vec![]), &[256, 257], 7, true),
            Err(RendererError::InvalidConversation { message })
                if message == "the sampled tokens of the `assistant` message at index 7 must not be empty",
        ));
        assert!(matches!(
            rendering.push_recorded_response(&RecordedResponse::new(vec![256, 6]), &[256, 257], 7, true),
            Err(RendererError::InvalidConversation { message })
                if message == "the sampled tokens of the `assistant` message at index 7 continue after the stop token \
                    `</s>` at position 0",
        ));

        // The model cannot continue after a stop token.
        assert!(matches!(
            rendering.push_recorded_response(&RecordedResponse::new(vec![6, 256]), &[256, 257], 7, false),
            Err(RendererError::InvalidConversation { message })
                if message == "the incomplete message at index 7 cannot end with the stop token `</s>`",
        ));

        // An unknown identifier is invalid even if a recognized stop token follows it.
        assert!(matches!(
            rendering.push_recorded_response(&RecordedResponse::new(vec![999, 256]), &[256, 257], 7, true),
            Err(RendererError::InvalidConversation { message })
                if message == "unknown sampled token `999` at position 0 of the `assistant` message at index 7",
        ));
        assert!(matches!(
            rendering.push_recorded_response(&RecordedResponse::new(vec![5, 6, 256]), &[256, 257], 7, true),
            Err(RendererError::InvalidConversation { message })
                if message == "cannot append `3` tokens at position 6 for capacity `8`",
        ));

        // Sampled tokens are supervised whatever the supervision of the tokens around them is.
        rendering.push_tokens(&[7]).unwrap();
        let rendered = rendering.finish().unwrap();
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
    fn test_is_special_token() {
        // Token 255 is an incomplete character, and the tokenizer has no token 999.
        let tokenizer = TestTokenizer::new(&["<s>"]);
        assert!(is_special_token(&tokenizer, 256));
        assert!(!is_special_token(&tokenizer, 97));
        assert!(!is_special_token(&tokenizer, 0xff));
        assert!(!is_special_token(&tokenizer, 999));
    }

    #[test]
    fn test_describe_token() {
        let tokenizer = TestTokenizer::new(&["</s>"]);
        assert_eq!(describe_token(&tokenizer, 256), "`</s>`");
        assert_eq!(describe_token(&tokenizer, 999), "identifier `999`");
    }

    #[test]
    fn test_require_text() {
        assert_eq!(require_text(&ContentPart::Text("A".to_string()), "Test"), Ok("A"));
        for content in
            [ContentPart::Image { token_count: 1 }, ContentPart::Audio { token_count: 1 }, ContentPart::video(1, [0])]
        {
            assert!(matches!(
                require_text(&content, "Test"),
                Err(RendererError::InvalidConversation { message })
                    if message == "the Test renderer accepts only text",
            ));
        }
    }

    #[test]
    fn test_content_output() {
        assert_eq!(content_output(&ToolResult::new("A"), "Test"), Ok([ContentPart::Text("A".to_string())].as_slice()));
        assert!(matches!(
            content_output(&ToolResult::new("A").with_is_error(true), "Test"),
            Err(RendererError::InvalidConversation { message })
                if message == "the Test format has no failed tool results",
        ));
        assert!(matches!(
            content_output(&ToolResult::new(JsonValue::Null), "Test"),
            Err(RendererError::InvalidConversation { message })
                if message == "the Test format has no JSON tool results",
        ));
    }
}
