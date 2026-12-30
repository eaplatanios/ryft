<p align="center">
  <img
    src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-sequences-wordmark.svg"
    alt="ryft-sequences" width="576">
</p>

---

<p align="center">
  Sequence Processors like Tokenizers and Renderers for Ryft
</p>

---

<p align="center">
  <a href="https://github.com/eaplatanios/ryft/actions/workflows/ci.yaml"><img
    src="https://github.com/eaplatanios/ryft/actions/workflows/ci.yaml/badge.svg?branch=main" alt="CI on main"></a>
  <a href="https://crates.io/crates/ryft-sequences"><img
    src="https://img.shields.io/crates/v/ryft-sequences.svg" alt="Crates.io"></a>
  <a href="https://docs.rs/ryft-sequences"><img
    src="https://docs.rs/ryft-sequences/badge.svg" alt="API Reference"></a>
  <a href="https://platanios.ai/ryft/training/sequences.html"><img
    src="https://img.shields.io/badge/guide-platanios.ai%2Fryft-blue" alt="Guide"></a>
</p>

`ryft-sequences` prepares the token sequences that language models read and interprets the tokens that they sample.
Its three main modules are:

- [`tokenizers`](#encoding-and-decoding-text) encodes text as a sequence of token identifiers (i.e., `TokenId`, an alias
  for `usize`) and decodes the identifiers back into text.
- [`renderers`](#rendering-a-conversation) turns a conversation into the token sequence that a chat model was trained on
  and turns the tokens that a model samples back into a message. Each renderer uses a tokenizer for the text in its
  format.
- [`trees`](#joining-sequences-with-a-common-start) joins sequences that start with the same tokens, so that a model
  processes those tokens only once.

The crate also defines `Processor`, a transformation that can return its output with an `Alignment` between the
positions of the output and the input. `Processor::then` joins several transformations, such as your own text formatting
and normalization followed by a tokenizer. The result of `process_with_alignment` tells you which of your values each
token came from. `Annotations` attaches labels to parts of a sequence and finds the corresponding parts of the output.
`AnnotatedText` labels the parts of a text while you write it. A `StreamingProcessor` transforms a sequence as its
chunks arrive. The [API documentation](https://docs.rs/ryft-sequences) has examples.

The crate runs on the host and depends on no other Ryft crate. Add it on its own with `cargo add ryft-sequences` and
import its types from `ryft_sequences`, or enable the `sequences` feature of `ryft` and import the same types from
`ryft::sequences`. The examples below use `ryft`. Its default features include XLA, which they do not need, so run
`cargo add ryft --no-default-features --features sequences` in a Cargo project, put one of the examples in `src/main.rs`
and run `cargo run`. The [sequence processing guide][guide] walks through a complete example that runs on the host.

## Encoding and Decoding Text

Use `HuggingFaceTokenizer` to load a release with a `tokenizer.json` file and `TekkenTokenizer` to load one with a
`tekken.json` file. If you already have the vocabulary in memory, `BytePairEncodingTokenizer::from_ranks` takes the
ordinary token bytes in rank order, a regular expression and the special token strings in identifier order. It uses the
same byte pair encoding (BPE) rules as Tekken. All three implement `Tokenizer`, so the same code can encode text, look
up vocabulary entries and decode a stream of tokens.

The ranked tokenizer encodes each match of the regular expression separately and drops text between matches. For
example, `[a-z]+` splits `ab-cd` into `ab` and `cd`. The second piece still starts at byte 3 in the alignment. Use
`(?s).+` to keep each entire run of ordinary text together, including newlines.

`Tokenizer::encode` takes a `SpecialTokenEncoding` argument. Pass `SpecialTokenEncoding::Literal` for user input so that
a string spelling a special token stays ordinary text. Pass `SpecialTokenEncoding::Parse` to recognize special tokens in
trusted text.

Some models do not flag all the markers of their chat format as special tokens, so `SpecialTokenEncoding::Literal`
still recognizes `<think>`, for example. Use `HuggingFaceTokenizer::with_special_tokens` to flag them after loading.
The renderer needs the markers of the selected template (e.g., `GlmTemplate::V5_4.special_tokens()`).

Encoding never adds tokens that the text does not contain. If a model expects a token at the start of its input, insert
it before the tokens of the text. `HuggingFaceTokenizer::start_token` returns the one that a `tokenizer.json` names in
its template. A renderer inserts all the special tokens of its format.

Pass `SpecialTokenDecoding::Keep` to `Tokenizer::decode` or `Tokenizer::decoder` to include special token strings in the
decoded text. Pass `SpecialTokenDecoding::Skip` to omit them.

### Tokenizer Example

The example defines a small `tokenizer.json` in memory. Its vocabulary has the special tokens of Mistral 5, one token
for each character that the example uses, with `Ġ` as the byte level space, and the merged token `hi`. It parses a
response both at once and as a stream, continues a reply from the first letter and inserts four image features into a
new prompt.

```rust
use ryft::sequences::{HuggingFaceTokenizer, SpecialTokenDecoding, SpecialTokenEncoding, Tokenizer};

const DEFINITION: &str = r#"{
    "added_tokens": [{"id": 9, "content": "<s>", "special": true}],
    "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
    "post_processor": {
        "type": "TemplateProcessing",
        "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
        "special_tokens": {"<s>": {"id": "<s>", "ids": [9], "tokens": ["<s>"]}}
    },
    "decoder": {"type": "ByteLevel"},
    "model": {
        "type": "BPE",
        "vocab": {"a": 0, "b": 1, "c": 2, "Ġ": 3, "ab": 4, "abc": 5, "<": 6, "s": 7, ">": 8},
        "merges": [["a", "b"], ["ab", "c"]]
    }
}"#;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let tokenizer = HuggingFaceTokenizer::from_json(DEFINITION)?;

    let mut prompt = tokenizer.encode("abc", SpecialTokenEncoding::Literal)?;
    assert_eq!(prompt, vec![5]);
    prompt.splice(0..0, tokenizer.start_token());
    assert_eq!(prompt, vec![9, 5]);

    let parsed = tokenizer.encode("abc ab<s>", SpecialTokenEncoding::Parse)?;
    assert_eq!(parsed, vec![5, 3, 4, 9]);
    assert_eq!(tokenizer.decode(&parsed, SpecialTokenDecoding::Keep)?, "abc ab<s>");
    assert_eq!(tokenizer.decode(&parsed, SpecialTokenDecoding::Skip)?, "abc ab");

    let literal = tokenizer.encode("abc ab<s>", SpecialTokenEncoding::Literal)?;
    assert_eq!(literal, vec![5, 3, 4, 6, 7, 8]);
    assert_eq!(tokenizer.decode(&literal, SpecialTokenDecoding::Skip)?, "abc ab<s>");

    let bytes = tokenizer.token_bytes(3).unwrap();
    assert_eq!(bytes, "Ġ".as_bytes());
    assert_eq!(tokenizer.token_ids_for_bytes(bytes).collect::<Vec<_>>(), vec![3]);
    assert_eq!(tokenizer.decode(&[3], SpecialTokenDecoding::Keep)?, " ");

    Ok(())
}
```

The text `abc` encodes as one token with identifier 5. The template in `post_processor` starts a prompt with `<s>`,
so `start_token` returns 9. It returns `None` for a tokenizer without such a template.

With `Parse`, the tokenizer first finds `<s>` and gives it identifier 9. It encodes the remaining `abc ab` as one piece.
The byte level alphabet spells the space as `Ġ`, so the piece starts as the symbols `a`, `b`, `c`, `Ġ`, `a` and `b`.
Merging repeatedly joins the adjacent pair with the lowest rank. The first merge turns both `a b` pairs into `ab`, and
the second turns the first `ab c` into `abc`, which leaves `[5, 3, 4]`. Decoding with `Keep` restores the final `<s>`.
Decoding with `Skip` drops it.

With `Literal`, `<s>` is ordinary text and becomes the three tokens `<`, `s` and `>`. Decoding returns it unchanged even
when skipping special tokens, because none of these identifiers is special. Remove `["ab", "c"]` from the merges and
`abc` no longer forms, so `parsed` becomes `[4, 2, 3, 4, 9]`.

### Loading a Tokenizer

Use `HuggingFaceTokenizer::from_file` for a `tokenizer.json` with a byte level alphabet or Unicode characters with
byte fallback. The Hugging Face [`tokenizers` crate](https://crates.io/crates/tokenizers) encodes ordinary text. Ryft
preserves the identifiers in the file, including gaps, and handles added tokens and streams. Load a tokenizer once and
reuse it across inputs to share its vocabulary, merge tables and encoding cache. Some files (e.g., those of Qwen 3)
normalize text to [NFC](https://unicode.org/reports/tr15/), so decoding returns `é` as one character even if the input
spelled it as `e` and a combining accent. Alignments still refer to the bytes of the input.

For Unicode models such as Gemma, the tokenizer uses the merge rules to find spaces where it can start an independent
piece. It encodes the pieces together so that the encoder can reuse them across documents. If whole passages repeat,
`tokenizer.with_segment_cache(8 * 1024 * 1024)` also keeps up to 8 MiB of text and token identifiers. Clones share
this cache. It is disabled by default because it retains input text and adds work when each passage appears only once.

Use `TekkenTokenizer::from_file` for a `tekken.json` that assigns a rank to each ordinary byte string. Both loaders
return `TokenizerError::Serialization` if the file is malformed or requires an unsupported feature, such as dropout in
a `tokenizer.json`.

If `T` implements `Tokenizer`, so do `&T`, `Box<T>` and `Arc<T>`. Use `Arc<T>` to share a tokenizer across threads.

### Looking Up Tokens

Use `token` and `token_id` to look up a vocabulary string by identifier or vice versa. Use `token_bytes` to borrow the
bytes of an entry. In the example, token 3 has the UTF-8 bytes of `Ġ` and decodes to a space. A Tekken token can hold
just the first byte of a character, in which case `token` returns `None` and `token_bytes` still returns that byte.

`token_ids_for_bytes` returns every identifier with exactly those bytes. For example, in a Unicode BPE vocabulary with
byte fallback, both `A` and `<0x41>` represent the byte `0x41`. Looking up `b"A"` returns both identifiers. Use
`token_id("<0x41>")` if you need the fallback token specifically.

### Encoding Independent Documents

Use `BatchTokenEncoder::new(&tokenizer)` to prepare documents that must stay separate. For example, encoding the
documents `["ab", "", "c"]` with the tokenizer above gives `tokens() == [4, 2]` and `offsets() == [0, 1, 1, 2]`. The
equal offsets mark the empty document. Encoding the same strings as chunks of one stream gives the single token `5`
for `abc`.

`encode_with_alignment` returns the batch and one alignment per document. Each alignment starts at byte and token zero.
For example, token zero of the third document comes from its bytes `0..1`. Its position in the flat buffer is
`offsets()[2]`. If encoding fails, the error identifies the first failing document in input order.

The default encoder runs serially. For large batches, enable the `parallel` feature of `ryft-sequences` and call
`with_workers` with a `NonZeroUsize` to start a private pool. Reuse the encoder across batches. Workers share a
thread-safe tokenizer and handle whole documents. Small batches run serially. If the caller already parallelizes
data preparation, use the serial encoder to avoid competing pools.

### Encoding a Stream

Call `Tokenizer::encoder` once per stream and pass each new chunk of text to `process`. Later text can continue a word
or complete an added token, so a chunk can yield no tokens. Pass the last chunk to `finish`, or an empty one if the
stream has already ended. Together, the chunks give the same tokens as `Tokenizer::encode` on the complete text.

The encoder returns tokens once it can tell that later text cannot change them. If a byte level tokenizer does not split
text into pieces, or if its pattern depends on earlier text or has a construct that Ryft cannot analyze (e.g., a
backreference), the encoder waits for an added token or the end of the stream instead.

### Decoding a Stream

Call `Tokenizer::decoder` once per stream and pass each new chunk of identifiers to `process`. A character can span
several tokens, so a chunk can yield no text. Pass the last chunk to `finish` as for an encoder. Together, the chunks
give the same text as `Tokenizer::decode` on the complete sequence.

The encoder and the decoder both implement `StreamingProcessor`. Use `StreamingProcessor::then` to pass the output for
each chunk to a step of your own, such as one that filters the decoded text.

### Tracing Tokens to Text

`Tokenizer::encode_with_alignment` and `Tokenizer::decode_with_alignment` also return an `Alignment` between the tokens
and the bytes of the text. Use the first to find the tokens of a word that you want to label, and the second to find the
text that a sampled token contributes to. When decoding, tokens that share a character all map to the entire character.
Use `encode` and `decode` when you do not need the alignment, since recording it takes additional time and memory.

Use `Tokenizer::encoding_processor` and `Tokenizer::decoding_processor` to combine these steps with other processors.
Both return a `Processor`. The encoder and the decoder of a stream do not record an alignment.

A token can merge the end of one part of a text with the start of the next one. If you need separate tokens for each
part, write the text and the labels of its parts to an `AnnotatedText` and encode it with a `SplitTokenEncoder`. The
encoder splits the text at the start and the end of the labels that you select and encodes each piece on its own. A
label can also be empty to mark where your application left something out. It then keeps its place between two tokens.
The [`SplitTokenEncoder` documentation][split-token-encoder] has an example that follows labels from the text to the
tokens.

## Rendering a Conversation

In the `renderers` module, a `Conversation` holds messages, tool declarations and an optional `ReasoningEffort`. A
`Renderer` implements the format of one model family for those types, using a `Tokenizer` for the text in the format.

| Renderer           | Format                                                              |
| ------------------ | ------------------------------------------------------------------- |
| `GemmaRenderer`    | Instruction-tuned Gemma 4, with a `GemmaTemplate` for each release  |
| `GlmRenderer`      | GLM 5.2, 5.3, and 5.4, selected with `GlmTemplate`                  |
| `InklingRenderer`  | Inkling 2 Mini and Small with `InklingTemplate::V2`                 |
| `MistralRenderer`  | Mistral 5 with `MistralTemplate::V5`                                |
| `MuseRenderer`     | Muse Glimmer 1.5 with `MuseTemplate::Glimmer1_5`                    |

A `Message` is a list of `MessagePart`s, which are text or media, commentary, reasoning, tool calls and tool results.
`Message::text` creates a message with a single text, and functions such as `Message::with_reasoning` and
`Message::with_tool_call` append one part each. The parts keep the order in which you append them.

```rust
use ryft::sequences::{JsonValue, Message, RendererError, Role, ToolCall, ToolResult};

fn main() -> Result<(), RendererError> {
    let source = r#"{ "city" : "Paris" }"#;
    let call = ToolCall::new("weather", JsonValue::parse(source)?)?;
    let verbatim = ToolCall::from_json("weather", source)?;
    assert_eq!(call.arguments(), verbatim.arguments());
    assert_eq!(call.arguments_json(), None);
    assert_eq!(verbatim.arguments_json(), Some(source));

    let id = "call_1";
    let result = ToolResult::new("Rain").with_name("weather").with_call_id(id);
    let messages = [
        Message::text(Role::User, "Do I need an umbrella in Paris?"),
        Message::new(Role::Assistant)
            .with_reasoning("The weather decides that.")
            .with_tool_call(verbatim.with_id(id)),
        Message::new(Role::Tool).with_tool_result(result),
        Message::text(Role::Assistant, "Yes."),
    ];
    assert_eq!(messages[1].parts().len(), 2);

    Ok(())
}
```

Use `Conversation::validate` to check the roles and parts. Each renderer also checks its format. For example, only
Muse Glimmer 1.5 has commentary, and only another tool call can follow a tool call in GLM and Mistral 5. See the
[table of supported parts][message-parts] for each format.

GLM and Mistral 5 omit names and identifiers from results. Supply results in call order. GLM 5.3 and 5.4 can also
restore that order when the calls and results have unique identifiers and every result matches a call. All built-in
renderers reject results marked as errors. To describe a failure to the model, put the explanation in the output.

For complete histories, use `Conversation::validate_tool_history` to check references or
`Conversation::validate_tool_result_order` to also check result order. The latter counts every call and result when
computing positions, but can only match them by identifier. Check the placement of anonymous results yourself. Give
each result an explicit name for [stable replay](#sampled-tokens).

### Declaring and Calling Tools

Use `ToolCall::new` to let the template format an argument object. `JsonValue::parse` preserves key order and
distinguishes integers from floats. If a caller supplies the arguments as a JSON string, `ToolCall::from_json` checks
for one object without repeated keys, even in nested objects. The built-in renderers use the parsed object. You can
retrieve the original string with `arguments_json()`, including the spaces around the colon in the example. To replay
sampled tokens exactly, keep the [response tokens](#sampled-tokens) as well.

A `Tool` tells the model what a function accepts and can also describe what it returns. Declare the function on its own
for Gemma 4 or group it with other functions in a `ToolNamespace` for Muse Glimmer 1.5.

```rust
use ryft::sequences::{Conversation, JsonError, JsonValue, Tool, ToolDeclaration, ToolNamespace};

fn main() -> Result<(), JsonError> {
    let weather = Tool::new("weather")
        .with_description("Look up the weather.")
        .with_parameters(JsonValue::parse(r#"{"type":"object","properties":{"city":{"type":"string"}}}"#)?)
        .with_return_schema(JsonValue::parse(r#"{"type":"object","description":"Weather at the requested city."}"#)?);
    let standalone = Conversation::default().with_tool(weather.clone());
    let grouped = Conversation::default().with_tool(ToolNamespace::new("travel").with_tool(weather));
    assert!(matches!(standalone.tools(), [ToolDeclaration::Function(_)]));
    assert!(matches!(grouped.tools(), [ToolDeclaration::Namespace(namespace)] if namespace.name() == "travel"));
    Ok(())
}
```

Use the qualified name `travel.weather` for the call and its result in Muse. Use `with_defer_loading` on a namespace or
function to defer its declaration. The other renderers reject namespaces.

If you supply a return schema, Gemma 4 requires an object schema and shows the model its type and description. GLM
includes the full schema. The remaining formats omit the return schema. The caller checks the actual result against
the schema.

### Rendering and Parsing

- `Renderer::maximum_sequence_length` gives the context limit. Subtract the prompt length to get the remaining token
  budget for a response.
- `Renderer::render` returns a `RenderedConversation` for training and scoring. It holds the tokens, a supervision mask
  that marks the tokens of the assistant messages, and the ranges of the placeholder tokens that the features of images,
  audio and video replace.
- `Renderer::render_prompt` returns the context for sampling the next response, including the generation prefix of the
  format, if it has one. To choose how the response starts, end the conversation with an assistant message that has the
  first parts of the response and `Message::with_is_complete(false)`. If the last part is text, commentary or reasoning,
  the model continues it in the middle. To resume a fully sampled response after a token limit, attach the tokens so
  far with `Message::with_sampled_tokens`. For a response that continues an authored prefix, keep the prefix and the
  sampled suffix together with [`ResponseTokens`][sampled-tokens].
- `Renderer::stop_tokens` returns the tokens that end a response.
- `Renderer::parse` turns a response into an assistant `Message` with its parts in the order in which the model sampled
  them. `Renderer::parse_with_regions` also labels the sampled tokens of each part.
- `Renderer::response_parser` returns a `ResponseParser` for a given prompt. It takes tokens as the model samples them
  and returns [deltas][responses] for text, [tool calls](#streaming-tool-calls) and their boundaries. A `MessageBuilder`
  collects the deltas into an assistant message. If the prompt continues a message or opens a thought, use
  `ResponseParser::parse` even when you have the complete response. GLM opens a thought by default and Gemma 4
  does so after tool results.

### Renderer Example

This example defines a small `tokenizer.json` in memory. Its vocabulary has the special tokens of Mistral 5, one token
for each character that the example uses, with `Ġ` as the byte level space, and the merged token `hi`. The example
renders a prompt, parses the response that a model sampled from it, both at once and as a stream, and renders the next
prompt.

```rust
use ryft::sequences::{
    ContentPart, Conversation, HuggingFaceTokenizer, Message, MistralRenderer, MistralTemplate, Renderer,
    ResponseDelta, ResponsePartKind, ResponseTokens, Role, SpecialTokenDecoding, StreamingProcessor, Tokenizer,
};

const DEFINITION: &str = r#"{
    "added_tokens": [
        {"id": 19, "content": "<s>", "special": true},
        {"id": 20, "content": "</s>", "special": true},
        {"id": 21, "content": "[INST]", "special": true},
        {"id": 22, "content": "[/INST]", "special": true},
        {"id": 23, "content": "[AVAILABLE_TOOLS]", "special": true},
        {"id": 24, "content": "[/AVAILABLE_TOOLS]", "special": true},
        {"id": 25, "content": "[TOOL_RESULTS]", "special": true},
        {"id": 26, "content": "[/TOOL_RESULTS]", "special": true},
        {"id": 27, "content": "[TOOL_CALLS]", "special": true},
        {"id": 28, "content": "[ARGS]", "special": true},
        {"id": 29, "content": "[SYSTEM_PROMPT]", "special": true},
        {"id": 30, "content": "[/SYSTEM_PROMPT]", "special": true},
        {"id": 31, "content": "[THINK]", "special": true},
        {"id": 32, "content": "[/THINK]", "special": true},
        {"id": 33, "content": "[MODEL_SETTINGS]", "special": true},
        {"id": 34, "content": "[/MODEL_SETTINGS]", "special": true},
        {"id": 35, "content": "[IMG]", "special": true},
        {"id": 36, "content": "[IMG_BREAK]", "special": true},
        {"id": 37, "content": "[IMG_END]", "special": true}
    ],
    "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
    "decoder": {"type": "ByteLevel"},
    "model": {
        "type": "BPE",
        "vocab": {
            "{": 0, "\"": 1, "}": 2, ":": 3, "_": 4, "Ġ": 5, "H": 6, "a": 7, "e": 8, "f": 9, "g": 10, "h": 11,
            "i": 12, "n": 13, "o": 14, "r": 15, "s": 16, "t": 17, "hi": 18
        },
        "merges": [["h", "i"]]
    }
}"#;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let renderer = MistralRenderer::new(HuggingFaceTokenizer::from_json(DEFINITION)?, MistralTemplate::V5)?;
    let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
    let prompt = renderer.render_prompt(&conversation)?;
    assert_eq!(
        renderer.tokenizer().decode(prompt.tokens(), SpecialTokenDecoding::Keep)?,
        r#"<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Hi[/INST]"#,
    );

    // A model samples `h`, `i`, ` `, `t`, `h`, `e`, `r`, `e` and `</s>` from the prompt.
    let sampled = vec![11, 12, 5, 17, 11, 8, 15, 8, 20];
    let response = renderer.parse(&sampled)?;
    assert_eq!(response, Message::text(Role::Assistant, "hi there"));

    // An application can also show the text while the model is sampling.
    let mut parser = renderer.response_parser(&prompt)?;
    let mut builder = parser.message_builder()?;
    let mut part = None;
    let mut text = String::new();
    for token in &sampled {
        let deltas = parser.process(&[*token])?;
        for delta in &deltas {
            match delta {
                ResponseDelta::PartStart(kind) => part = Some(*kind),
                ResponseDelta::Text(fragment) if part == Some(ResponsePartKind::Text) => text.push_str(fragment),
                ResponseDelta::PartEnd => part = None,
                _ => {}
            }
        }

        if let Some(message) = builder.process(&deltas)? {
            assert_eq!(message, response);
        }
    }
    assert_eq!(text, "hi there");
    let last = parser.finish(&[])?;
    assert_eq!(builder.finish(&last)?, None);

    // The next prompt starts with the first prompt and the sampled tokens.
    let next_conversation = conversation
        .clone()
        .with_message(response.clone().with_sampled_tokens(sampled.clone()))
        .with_message(Message::text(Role::User, "Hi again"));
    let next_prompt = renderer.render_prompt(&next_conversation)?;
    let sampled_span = prompt.tokens().len()..prompt.tokens().len() + sampled.len();
    assert_eq!(&next_prompt.tokens()[..sampled_span.start], prompt.tokens());
    assert_eq!(&next_prompt.tokens()[sampled_span.clone()], sampled);
    assert_eq!(next_prompt.sampled_spans(), &[sampled_span.clone()]);

    // Without the sampled tokens, the renderer encodes `hi there` again, which merges `h` and `i`.
    let rendered = renderer.render(&conversation.clone().with_message(response))?;
    assert_eq!(&rendered.tokens()[sampled_span.start..], &[18, 5, 17, 11, 8, 15, 8, 20]);

    // This time the caller supplies `h` and the model samples only `i` and `</s>`.
    let start = Message::text(Role::Assistant, "h").with_is_complete(false);
    let continued = renderer.render_prompt(&conversation.clone().with_message(start))?;
    let suffix = vec![12, 20];
    let parser = renderer.response_parser(&continued)?;
    let builder = parser.message_builder()?;
    let reply = parser.then(builder).finish(&suffix)?.unwrap();
    assert_eq!(reply, Message::text(Role::Assistant, "hi"));

    // Replace the incomplete message with the reply, preserving both the prefix and the sample.
    let response_tokens = ResponseTokens::from_prompts(&prompt, &continued, suffix)?;
    let reply = reply.with_response_tokens(response_tokens);
    let replay = renderer.render(&conversation.clone().with_message(reply))?;
    let offset = prompt.tokens().len();
    assert_eq!(&replay.tokens()[offset..], &[11, 12, 20]);
    assert_eq!(replay.sampled_spans(), &[offset + 1..offset + 3]);

    // Another sample follows the greeting with a call to `hi`. Its argument span counts the initial `h` too.
    let suffix = [12, 27, 18, 28, 0, 2, 20];
    let mut annotations = None;
    let parser = renderer.response_parser(&continued)?;
    parser.with_argument_annotations(&mut annotations).finish(&suffix)?;
    let tokens = [continued.continued_tokens(renderer.stop_tokens()), &suffix].concat();
    let decoded = renderer.tokenizer().decode(&tokens, SpecialTokenDecoding::Keep)?;
    assert_eq!(decoded, "hi[TOOL_CALLS]hi[ARGS]{}</s>");
    let annotations = annotations.unwrap();
    let (bytes, arguments) = &annotations.entries()[0];
    assert_eq!(arguments.part(), 1);
    assert_eq!(&decoded[bytes.clone()], "{}");

    // Each of the four image features replaces one placeholder embedding. Keep the two marker embeddings.
    let image = ContentPart::ImageGrid { rows: 2, columns: 2 };
    let user = Message::new(Role::User).with_content_part(image);
    let illustrated = renderer.render_prompt(&Conversation::new(vec![user]))?;
    let rows = illustrated.image_groups().next().unwrap();
    let mut embeddings = vec![0.0; illustrated.tokens().len()];
    embeddings[rows[0].clone()].copy_from_slice(&[1.0, 2.0]);
    embeddings[rows[1].clone()].copy_from_slice(&[3.0, 4.0]);
    assert_eq!(&embeddings[rows[0].start..=rows[1].end], &[1.0, 2.0, 0.0, 3.0, 4.0, 0.0]);

    Ok(())
}
```

The first prompt is the 34 tokens of `<s>`, the model settings block and the user message. Mistral 5 has no generation
prefix, so the model samples its response right after `[/INST]`. The response has nine tokens, which `Renderer::parse`
reads as the text `hi there` up to the stop token `</s>`. In this example each ordinary token produces one letter or
space. The application displays only the text part because reasoning and commentary also use `ResponseDelta::Text`.
`MessageBuilder::process` returns the message as soon as it receives `End`, here on the ninth token. The final empty
flush returns `None`. Always check the result of both `process` and `finish`.

`Message::with_sampled_tokens` keeps those nine tokens with the parsed message. The next prompt then holds them at
positions 34 to 42, where the first prompt ended, and `RenderedConversation::sampled_spans` reports that range.
The user message `Hi again` follows them.

Rendering the parsed message without its sampled tokens encodes the text `hi there` again. The tokenizer merges `h`
and `i` into `hi` with identifier 18. The response now has eight tokens. Remove `["h", "i"]` from the merges and the
assertion about the eight tokens fails, because the tokenizer then has just one encoding of `hi there`.

When the caller supplies `h`, the prompt grows by one token. Before processing the suffix, `parser.message_builder()`
creates a builder that already has the `h`. The parser emits only new deltas. Joining the two processors with `then`
lets the application pass in `i` and `</s>` and get the whole message `hi` back.

`ResponseTokens::from_prompts` saves the extra token and its supervision bit alongside the two sampled tokens. The
replay contains `h`, `i` and `</s>` at positions 34 through 36. Only positions 35 and 36 belong to the sampled span.
Two replies that read `hi` can have different scores because the model assigns probabilities to each token given the
preceding ones. Predicting `hi` in one step differs from predicting `i` after `h`.

### Streaming Tool Calls

If a server sends decoded text, use `ResponseTextParser` with the response format of the model. Prefer `ResponseParser`
when you have the tokens. It can distinguish a special token from ordinary text with the same spelling. Both parsers
emit the same kinds of deltas.

Here the model says `Checking.` and starts a call to `weather`. The first chunk stops at `wea`. The caller can show the
completed sentence while the function name is still uncertain.

```rust
use ryft::sequences::{
    ArgumentSyntax, JsonValue, Message, MessageBuilder, MistralResponseFormat, ResponseDelta, ResponseEnd,
    ResponseTextParser, Role, StreamingProcessor, ToolCallDelta,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let start = "Checking.[TOOL_CALLS]wea";
    let arguments = r#"{"city": "Par\u0069s"}"#;
    let end = format!("ther[ARGS]{arguments}</s>");
    let parser = || ResponseTextParser::new(MistralResponseFormat::default());

    let mut annotations = None;
    let mut stream = parser().with_argument_annotations(&mut annotations);
    let mut builder = MessageBuilder::new();
    let first = stream.process(start)?;
    assert_eq!(builder.process(&first)?, None);
    assert_eq!(builder.parts(), Message::text(Role::Assistant, "Checking.").parts());

    let last = stream.finish(&end)?;
    assert_eq!(last[0], ResponseDelta::ToolCall(ToolCallDelta::Name("weather".to_string())));
    let message = builder.finish(&last)?.unwrap();
    let call = message.tool_calls().next().unwrap();
    assert_eq!(call.arguments(), &JsonValue::parse(r#"{"city":"Paris"}"#)?);

    // The parsed city is Paris. The original arguments still spell the `i` as a Unicode escape.
    let input = [start, &end].concat();
    let annotations = annotations.unwrap();
    let (bytes, label) = &annotations.entries()[0];
    assert_eq!(label.part(), 1);
    assert_eq!(label.syntax(), ArgumentSyntax::Json);
    assert_eq!(&input[bytes.clone()], arguments);

    // If sampling stops after the first chunk, only the sentence belongs to the message.
    let partial = parser().finish(start)?;
    assert_eq!(
        partial.last(),
        Some(&ResponseDelta::End(ResponseEnd::Interrupted { tool_name: Some("wea".to_string()) })),
    );
    let message = MessageBuilder::new().finish(&partial)?.unwrap();
    assert_eq!(message, Message::text(Role::Assistant, "Checking.").with_is_complete(false));

    Ok(())
}
```

In Mistral 5, `[ARGS]` confirms the name. `ToolCallDelta::Argument` introduces each named argument and
`ToolCallDelta::Value` carries its `ValueDelta`s. A string can arrive in several decoded fragments. A number waits for
a delimiter because `1` can still become `12`. Some formats put the name after the arguments. Treat the deltas as a
preview until the call closes and the application validates the arguments against the tool declaration.

To recover the original spelling, keep the decoded response and request `with_argument_annotations` before the first
chunk. A successful `finish` publishes `Annotations<Bytes, ToolCallArguments>` for completed calls, even if sampling
stops during a later call. A failed push leaves the destination empty even if you drain the deltas and finish. Each
label identifies the index in `Message::parts()` and the syntax. Here `Checking.` is part 0 and the call is part 1.

Slice the response at the annotated UTF-8 byte ranges. For text input, concatenate all chunks in order, including any
ignored suffix. For token input, prepend `prompt.continued_tokens(renderer.stop_tokens())` to the sample, as in the
[renderer example](#renderer-example). The parser counts the spelling of each marker and decodes the ordinary tokens
between markers with `SpecialTokenDecoding::Keep`. If decoding depends on context, reproduce those runs when building
the string. Tokens the parser skips after it stops reading contribute no bytes. Parts in the continued prefix count
toward the part index, but calls already open at the prompt boundary have no annotation.

`ArgumentSyntax::Json` marks the object in Inkling 2's `args` field or the JSON after Mistral 5's `[ARGS]`, including
any surrounding whitespace in Mistral. Pass JSON without repeated keys to `ToolCall::from_json` to preserve spaces and
escapes. `ArgumentSyntax::Native` marks the model's own syntax. Gemma 4 includes the opening `{` and everything up to
`<tool_call|>`, including trailing whitespace. GLM includes the argument tags and marks a call without arguments
with a point at its closing tag. Muse Glimmer 1.5 includes the entire invocation after `<|message|>`, including
surrounding whitespace. For exact token replay, keep the [sampled tokens](#sampled-tokens).

### Tracing Deltas to Their Sources

Use `with_alignment` to find the input behind each delta or `with_content_alignment` to also locate substrings of the
decoded text. The content alignment counts the UTF-8 bytes of all `ResponseDelta::Text` and `ValueDelta::StringContent`
fragments concatenated in emission order. For example, the `i` in `Paris` comes from all six bytes of `\u0069`.

```rust
use ryft::sequences::{MistralResponseFormat, ResponseTextParser, StreamingProcessor};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input = r#"[TOOL_CALLS]weather[ARGS]{"city": "Par\u0069s"}</s>"#;
    let mut annotations = None;
    let mut deltas = None;
    let mut content = None;
    let stream = ResponseTextParser::new(MistralResponseFormat::default())
        .with_argument_annotations(&mut annotations)
        .with_content_alignment(&mut deltas, &mut content);
    stream.finish(input)?;

    let annotations = annotations.unwrap();
    let (bytes, _) = &annotations.entries()[0];
    assert_eq!(&input[bytes.clone()], r#"{"city": "Par\u0069s"}"#);

    // The first delta opens the call. The second gives its name.
    let name = deltas.unwrap().sources(&[1..2])?;
    assert_eq!(&input[name[0].clone()], "weather");
    let letter = content.unwrap().sources(&[3..4])?;
    assert_eq!(&input[letter[0].clone()], r#"\u0069"#);

    Ok(())
}
```

Both parsers return a `TrackedResponseParser` when you request annotations or alignments. Before the first chunk,
chain `with_argument_annotations` and `with_content_alignment` in either order. For delta origins alone, use
`with_alignment(&mut deltas)` in place of `with_content_alignment`. Each method clears its destinations immediately and
replaces only those it configures. For example, calling `with_alignment` last keeps the destinations for content and
arguments. A successful `finish` publishes all results together, even on interruption. After a failed push, all
destinations stay empty.

Alignment sources count bytes for text input and sampled tokens for token input, across all chunks. Prompt contributions
count as generated. Token sources can cover a whole run when the tokenizer cannot distinguish the origins of individual
bytes. Argument annotations always count decoded bytes.

### Sampled Tokens

A model can sample different tokens for the same text, as in the [renderer example](#renderer-example), or use different
whitespace in the arguments of a tool call. Rendering a parsed message can change those tokens in ways that affect both
inference and training.

- The next prompt differs from the context that the model sampled its response in. A server cannot reuse the state that
  it cached for the conversation, and the model reads a history that it did not write.
- A training example supervises tokens that the model did not sample. In reinforcement learning, the rewards and log
  probabilities of a rollout belong to the sampled tokens.

For a fully sampled response, use `Message::with_sampled_tokens`. For a continuation, render both prompts with the same
history, tokenizer and settings. Parse the sampled suffix with the continued prompt and replace the incomplete message
as in the example. If the template has already opened a new block, the parser may return only the last block. To recover
earlier parts such as tool calls, parse `response_tokens.tokens()` with the parser for the original prompt.

If sampling pauses, mark the assistant message incomplete and keep its response tokens. When sampling resumes, use
`ResponseTokens::append_sampled_tokens` to preserve the original sampling boundary. Call
`Message::without_response_tokens` before editing the reply. Otherwise the renderer still replays the original tokens.

If the model reached a stop token, the next rendering starts with the original prompt followed by that exact response.
The guarantee holds for valid conversations that fit in the context when you keep the renderer, tool declarations and
reasoning effort fixed, retain every sampled response and give every tool result a non-empty name.

- `RenderedConversation::sampled_spans` gives the range of each sampled suffix. All the tokens in it are supervised. Use
  the ranges to line up per-token values from sampling, such as log probabilities, with the rendered tokens.
- Keep the parsed message when possible. Gemma 4 uses its tool calls to name subsequent results. You can also retain a
  malformed response for training by attaching the sampled tokens to `Message::new(Role::Assistant)`.
- Authored assistant messages can render differently as the conversation grows. For example, Gemma 4 and GLM 5.2 drop
  reasoning before the last user message. Inkling 2 and Muse Glimmer 1.5 search the whole conversation for the names
  of unnamed tool results, so reusing a call identifier can change a previous result.
- If sampling stops early, the renderer still preserves the sampled tokens. When another message follows, the renderer
  supplies the missing terminators as context. Neither a prompt nor another sampled response can follow unfinished
  tokens directly. Muse Glimmer 1.5 permits both after `<|eom|>` because the model continues its turn after that marker.
- Rendering rejects empty samples, identifiers outside the vocabulary, tokens after a stop token and messages after
  sampled tokens that end the conversation (e.g., `<eos>` in Gemma 4 and `<|endoftext|>` in GLM).

The documentation of each renderer describes where its format puts sampled tokens.

### Replacing Media Placeholders

The media processor supplies the layout after encoding the image, audio or video. In the Mistral 5 example, a user sends
a grid of two rows and two columns. The example uses one number per embedding to show the replacement. The zeros between
and after the rows stand for the embeddings of `[IMG_BREAK]` and `[IMG_END]`. Keep both when inserting the four
features.

`image_groups()` gives the placeholder ranges of each image in order. A flat `ContentPart::Image` has one range. A
Mistral 5 `ContentPart::ImageGrid` has one per row. Use `image_spans()` when you only need the ranges across all images.

Gemma 4 and GLM 5.4 accept flat images and video. Their `video_spans()` gives one range per frame, excluding the
timestamp and delimiters. For constant-rate video, use `VideoTimestamp::from_frame_index(index, frame_rate)?` with
the original frame index and source frame rate. For variable-rate video, use `VideoTimestamp::from_secs_f64` with
the presentation time in seconds since the start of the video. You can also pass `std::time::Duration` values directly.

Gemma 4 truncates fractional seconds and writes `MM:SS`. GLM 5.4 rounds to one decimal place (e.g., `3.8 seconds`).
For GLM 5.4, supply the feature count and first timestamp of each temporal group after processing.
Gemma 4 E2B, E4B and Unified 12B also accept audio, with one range per clip in `audio_spans()`.

### Tracing Tokens to Messages

`Renderer::render_with_alignment` and `Renderer::render_prompt_with_alignment` return an `AlignedOutput`.
Call `into_parts` to get the `AnnotatedConversation` and its `Alignment`.

- `AnnotatedConversation::rendered` is the conversation that `render` or `render_prompt` returns.
- `AnnotatedConversation::turns` gives the tokens and the messages of each turn, including the delimiters that the
  format adds.
- `AnnotatedConversation::regions` labels the tokens of each message part, tool declaration, setting and generation
  prefix.
- `Alignment::sources` finds the messages that a token comes from and `Alignment::targets` finds the tokens that come
  from a message. Special tokens and other text that the format adds come from none.

Recording this information takes additional time and memory, so use `render` and `render_prompt` when you do not need
it. Tokens and messages do not always correspond one to one. Gemma 4 puts consecutive assistant messages in one turn and
encodes their text together, so a token can come from both. In this example the tokenizer merges the messages `A` and
`B` into one token. As before, the `tokenizer.json` in memory has the special tokens of the format and one token for
each character that the example uses. `Ċ` is the byte level line break.

```rust
use ryft::sequences::{
    Conversation, GemmaRenderer, GemmaTemplate, HuggingFaceTokenizer, Message, Projection, Renderer, Role,
};

const DEFINITION: &str = r#"{
    "added_tokens": [
        {"id": 14, "content": "<bos>", "special": true},
        {"id": 15, "content": "<eos>", "special": true},
        {"id": 16, "content": "<|turn>", "special": true},
        {"id": 17, "content": "<turn|>", "special": true},
        {"id": 18, "content": "<|think|>", "special": true},
        {"id": 19, "content": "<|channel>", "special": true},
        {"id": 20, "content": "<channel|>", "special": true},
        {"id": 21, "content": "<|tool>", "special": true},
        {"id": 22, "content": "<tool|>", "special": true},
        {"id": 23, "content": "<|tool_call>", "special": true},
        {"id": 24, "content": "<tool_call|>", "special": true},
        {"id": 25, "content": "<|tool_response>", "special": true},
        {"id": 26, "content": "<tool_response|>", "special": true},
        {"id": 27, "content": "<|\"|>", "special": true},
        {"id": 28, "content": "<|image>", "special": true},
        {"id": 29, "content": "<|image|>", "special": true},
        {"id": 30, "content": "<image|>", "special": true},
        {"id": 31, "content": "<|video|>", "special": true},
        {"id": 32, "content": "<|audio>", "special": true},
        {"id": 33, "content": "<|audio|>", "special": true},
        {"id": 34, "content": "<audio|>", "special": true}
    ],
    "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
    "decoder": {"type": "ByteLevel"},
    "model": {
        "type": "BPE",
        "vocab": {
            "A": 0, "B": 1, "AB": 2, "H": 3, "d": 4, "e": 5, "i": 6, "l": 7, "m": 8, "o": 9, "r": 10, "s": 11, "u": 12,
            "Ċ": 13
        },
        "merges": [["A", "B"]]
    }
}"#;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let tokenizer = HuggingFaceTokenizer::from_json(DEFINITION)?;
    let renderer = GemmaRenderer::new(tokenizer, GemmaTemplate::V4_12BUnified)?;
    let conversation = Conversation::new(vec![
        Message::text(Role::User, "Hi"),
        Message::text(Role::Assistant, "A"),
        Message::text(Role::Assistant, "B"),
    ]);
    let (conversation, alignment) = renderer.render_with_alignment(&conversation)?.into_parts();

    // The token `AB` at position 18 comes from messages 1 and 2.
    assert_eq!(alignment.sources(&[18..19])?, [1..3]);

    // Message 2 overlaps that token, but it takes both messages to contain it.
    assert_eq!(alignment.targets(&[2..3], Projection::Overlapping)?, [18..19]);
    assert!(alignment.targets(&[2..3], Projection::Contained)?.is_empty());
    assert_eq!(alignment.targets(&[1..3], Projection::Contained)?, [18..19]);

    // The format generates `<turn|>` at position 19 to close the turn that both messages share.
    assert!(alignment.sources(&[19..20])?.is_empty());
    let (range, turn) = conversation.turns().spans_at(19)?.next().unwrap();
    assert_eq!(range, &(11..20));
    assert_eq!(turn.messages(), [1, 2]);

    // The model learns to predict the tokens after the header of the turn, including `<turn|>`.
    let supervision = conversation.rendered().supervision();
    let targets = range.clone().filter(|position| supervision[*position]).collect::<Vec<_>>();
    assert_eq!(targets, [18, 19]);

    Ok(())
}
```

`Projection::Overlapping` selects every token that a message contributes to. `Projection::Contained` selects only the
tokens that come from nothing else. Message 2 alone contains no token, because message 1 supplies the first half of
`AB`. To train on message 2 only, you have to decide whether to include the shared token. The turn avoids that question.
It covers both messages and the delimiter `<turn|>`, which comes from neither message but which the model has to
predict.

Remove `["A", "B"]` from the merges and the first assertion fails, because each message then has its own token. Message
1 contains the token at position 18, message 2 contains the one at position 19, and `<turn|>` moves to position 20.

`Renderer::parse_with_regions` goes in the other direction. It returns the parsed message together with the same region
labels on the sampled tokens. Use it to find the log probabilities of a tool call or to mask the reasoning in a rollout,
for example.

### Training and Scoring

`RenderedConversation::supervision` marks the tokens that a model learns to predict. When training a next-token
predictor, shift the mask along with the targets. In the example above, the predictions at positions 17 and 18
contribute to the loss because the tokens at positions 18 and 19 are supervised.

The decoders in [`ryft-models`][ryft-models] pack rendered conversations into batches and weight the loss with that
mask, as its [scoring example][scoring-example] shows.

### Migrating Existing Conversations

- Use `GemmaRenderer::new(tokenizer, template)` for Gemma 4. Choose the checkpoint with `GemmaTemplate::V4E2B`,
  `V4E4B`, `V4_12BUnified`, `V4_26BA4B` or `V4_31B`. For Inkling 2 Mini and Small, use
  `InklingRenderer::new(tokenizer, InklingTemplate::V2)`. Standalone parsers use `GemmaResponseFormat` and
  `InklingResponseFormat`. Custom parsers can read Gemma tool calls with `GemmaToolCall` and `GemmaToolCallPiece`.
- Select the template when loading a GLM tokenizer and pass it to `GlmRenderer::new(tokenizer, template)`. Use
  `GlmTemplate::V5_2` for existing GLM 5.2 conversations. Versions 5.3 and 5.4 keep earlier reasoning by default and
  accept `low` reasoning effort in place of `none`.
- Use `MistralRenderer::new(tokenizer, MistralTemplate::V5)` for Mistral 5 and
  `MuseRenderer::new(tokenizer, MuseTemplate::Glimmer1_5)` for Muse Glimmer 1.5. For standalone parsing, use
  `MistralResponseFormat::default()` and `MuseResponseFormat::default()`, respectively.
- Handle `Role::Developer` and `ContentPart::ImageGrid` in exhaustive matches. Gemma 4 accepts developer instructions at
  the start. Muse Glimmer 1.5 also accepts later developer instructions and gives them their own block. The other
  renderers reject this role.
- Replace a uniform video literal with `ContentPart::video(token_count, timestamps)`. For different frame sizes, use
  `ContentPart::Video { frames }`, where each `VideoFrame::new(timestamp, token_count)` pairs a timestamp with
  a feature count. Pass `Duration` or `VideoTimestamp` values in non-decreasing order. `VideoFrame::timestamp()`
  returns a `VideoTimestamp`. Use `as_secs_f64()` to read its value in seconds.
- `Conversation::tools()` returns `&[ToolDeclaration]`. Match `Function` or `Namespace` and use `ToolNamespace::tools()`
  for the member functions. Existing calls to `with_tool` with a single `Tool` still work.

## Joining Sequences With a Common Start

You may want to train a model on several responses to the same prompt, or on conversations that branch off from one
another. A `Tree` holds such sequences and stores the nodes that they share once. Its nodes can have any type. Here
each node is a run of tokens with a label. The tree returns the existing node if an earlier sequence starts with the
same ones. `Tree::layout` then places all nodes one after another, so that a model can process them as one sequence.

### Tree Example

This example joins two responses to a prompt with three tokens. The labels tell the application which tokens to learn.

```rust
use ryft::sequences::Tree;

#[derive(PartialEq)]
enum Label {
    Prompt,
    Response,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut tree = Tree::new();
    for response in [vec![20, 21], vec![30]] {
        let prompt = tree.insert(None, (Label::Prompt, vec![10, 11, 12]))?;
        tree.insert(Some(prompt), (Label::Response, response))?;
    }

    // The prompt appears once. Both responses continue at position 3, right after the prompt.
    let layout = tree.layout(None, |(_, tokens)| tokens.len());
    let tokens = layout.nodes().iter().flat_map(|(_, (_, tokens))| tokens.iter().copied()).collect::<Vec<_>>();
    assert_eq!(tokens, [10, 11, 12, 20, 21, 30]);
    assert_eq!(layout.positions(), [0, 1, 2, 3, 4, 3]);

    // The model predicts each token from its output at the index of the token before it. Both responses start after
    // the last token of the prompt, which is at index 2.
    let mut targets = Vec::new();
    for (range, (label, _)) in layout.nodes() {
        if *label == Label::Response {
            targets.extend(range.clone().map(|index| (layout.predecessors()[index], tokens[index])));
        }
    }
    assert_eq!(targets, [(Some(2), 20), (Some(3), 21), (Some(2), 30)]);

    // The subtree of the prompt covers both responses, and each response covers only itself.
    let subtrees = layout.blocks().iter().map(|block| block.subtree()).collect::<Vec<_>>();
    assert_eq!(subtrees, [0..6, 3..5, 5..6]);

    Ok(())
}
```

Pass `positions` to the model and let the token at index `q` attend to the token at index `p` if `p <= q` and the
subtree of the block that contains `p` also contains `q`. The token 30 then sees the prompt and itself but neither 20
nor 21, although they come before it in the layout. The model computes the same outputs as for each sequence on its own.

Change the second response to `vec![20, 31]` and the layout contains the token 20 twice, because `insert` compares whole
nodes. Split a response into several nodes if you expect its parts to repeat.

The first argument of `layout` limits the number of tokens. A node that does not fit is left out together with
everything that continues it, and `is_truncated` reports that this happened. With `Some(5)`, the layout above keeps the
prompt and the first response. With `Some(4)`, it keeps the prompt and the second one.

### Graph Example

Sequences can also join again after they differ, such as a conversation that continues in the same way with and without
an instruction. A `Graph` stores what follows only once. A model needs a separate copy for each history, so `unfold`
turns the graph into a tree.

```rust
use ryft::sequences::Graph;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Graph::new();
    let question = graph.insert(&[], vec![10, 11])?;
    let instruction = graph.insert(&[question], vec![20])?;
    graph.insert(&[instruction, question], vec![30, 31])?;

    // The answer appears after the instruction and once more directly after the question.
    let tree = graph.unfold();
    let layout = tree.layout(None, |(_, tokens)| tokens.len());
    let tokens = layout.nodes().iter().flat_map(|(_, (_, tokens))| tokens.iter().copied()).collect::<Vec<_>>();
    assert_eq!(tokens, [10, 11, 20, 30, 31, 30, 31]);
    assert_eq!(layout.positions(), [0, 1, 2, 3, 4, 2, 3]);

    Ok(())
}
```

The tree has one copy of a node for each path that leads to it, so its size can grow exponentially with the number of
times that branches join again. Remove branches that you do not need with `filter` first. It also removes everything
that only the removed nodes lead to.

In this example each node has the same tokens on every path. In a chat format, the tokens can also depend on the nodes
before it, such as a header that only appears where the speaker changes. In that case, implement a `Processor` that
turns a whole path into tokens, run it on each of the `graph.paths()` and pass its output to `Tree::insert_path`. This
function finds the node that each token comes from, cuts the tokens where that node changes and joins equal starts.
If the paths share a long context, insert it once and add the rest of each path below it.
The [`trees` documentation][trees-module] has an example.

[guide]: https://platanios.ai/ryft/training/sequences.html
[split-token-encoder]: https://docs.rs/ryft-sequences/latest/ryft_sequences/tokenizers/struct.SplitTokenEncoder.html
[message-parts]: https://docs.rs/ryft-sequences/latest/ryft_sequences/renderers/index.html#message-parts
[sampled-tokens]: https://docs.rs/ryft-sequences/latest/ryft_sequences/renderers/index.html#sampled-tokens
[responses]: https://docs.rs/ryft-sequences/latest/ryft_sequences/renderers/responses/index.html
[ryft-models]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-models/README.md
[scoring-example]:
  https://github.com/eaplatanios/ryft/blob/main/crates/ryft-models/README.md#scoring-a-document-with-gemma-4
[trees-module]: https://docs.rs/ryft-sequences/latest/ryft_sequences/trees/index.html

#### License

<sup>
Licensed under either
<a href="https://github.com/eaplatanios/ryft/blob/main/LICENSE-APACHE">Apache License, Version 2.0</a> or
<a href="https://github.com/eaplatanios/ryft/blob/main/LICENSE-MIT">MIT license</a> at your option.
</sup>

<br>

<sub>
Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you,
as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
</sub>
