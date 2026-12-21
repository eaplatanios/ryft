<p align="center">
  <img
    src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-renderers-wordmark.svg"
    alt="ryft-renderers" width="559">
</p>

---

<p align="center">
  Conversation Renderers for Language Models in Ryft
</p>

---

<p align="center">
  <a href="https://github.com/eaplatanios/ryft/actions/workflows/ci.yaml"><img
    src="https://github.com/eaplatanios/ryft/actions/workflows/ci.yaml/badge.svg?branch=main" alt="CI on main"></a>
  <a href="https://crates.io/crates/ryft-renderers"><img
    src="https://img.shields.io/crates/v/ryft-renderers.svg" alt="Crates.io"></a>
  <a href="https://docs.rs/ryft-renderers"><img
    src="https://docs.rs/ryft-renderers/badge.svg" alt="API Reference"></a>
  <a href="https://platanios.ai/ryft/"><img
    src="https://img.shields.io/badge/guide-platanios.ai%2Fryft-blue" alt="Guide"></a>
</p>

`ryft-renderers` turns a conversation into the token sequence that a chat model was trained on, and turns the tokens
that a model samples back into a message. A `Conversation` holds `Message`s, the `Tool`s that the model may call and an
optional `ReasoningEffort`. A `Renderer` implements the format of one model family for those types, using a `Tokenizer`
from [`ryft-tokenizers`][ryft-tokenizers] for the text in the format. You can use this crate without the rest of Ryft.

| Renderer                 | Format                                                              |
| ------------------------ | ------------------------------------------------------------------- |
| `Gemma4Renderer`         | Instruction-tuned Gemma 4, with a `Gemma4Template` for each release |
| `Inkling2Renderer`       | Inkling 2                                                           |
| `Mistral5Renderer`       | Mistral 5                                                           |
| `MuseGlimmer1_5Renderer` | Muse Glimmer 1.5                                                    |

Use `JsonValue::parse` for tool arguments and parameter schemas. It preserves the key order and the distinction between
integers and floats that affect how the template spells JSON. Pass the values to `ToolCall::new` and
`Tool::with_parameters`, respectively.

- `Renderer::maximum_sequence_length` gives the context limit. Subtract the prompt length to get the remaining token
  budget for a response.
- `Renderer::render` returns a `RenderedConversation` for training and scoring. It holds the tokens, a supervision mask
  that marks the tokens of the assistant messages, and the ranges of the placeholder tokens that the features of images,
  audio and video replace.
- `Renderer::render_prompt` returns the context for sampling the next response, including the generation prefix of the
  format, if it has one.
- `Renderer::stop_tokens` returns the tokens that end a response.
- `Renderer::parse` turns a response into an assistant `Message` with reasoning, text and tool calls. For Gemma 4,
  `Gemma4Renderer::parse_response` also takes the prompt so it can detect a thought left unfinished after tool results.

## Example

This example defines a small `tokenizer.json` in memory. Its vocabulary has the special tokens of Mistral 5, one token
for each character that the example uses, with `Ġ` as the byte level space, and the merged token `hi`. The example
renders a prompt, parses the response that a model sampled from it and renders the next prompt.

Ryft includes `ryft::renderers` by default. This example uses only the `renderers` feature, which also enables
`tokenizers`, so you can skip XLA. Run `cargo add ryft --no-default-features --features renderers` in a Cargo project,
put the following code in `src/main.rs` and run `cargo run`.

```rust
use ryft::renderers::{ContentPart, Conversation, Message, Mistral5Renderer, Renderer, Role};
use ryft::tokenizers::{HuggingFaceTokenizer, SpecialTokenDecoding, Tokenizer};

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
        {"id": 34, "content": "[/MODEL_SETTINGS]", "special": true}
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
    let renderer = Mistral5Renderer::new(HuggingFaceTokenizer::from_json(DEFINITION)?)?;
    let conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
    let prompt = renderer.render_prompt(&conversation)?;
    assert_eq!(
        renderer.tokenizer().decode(prompt.tokens(), SpecialTokenDecoding::Keep)?,
        r#"<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Hi[/INST]"#,
    );

    // A model samples `h`, `i`, ` `, `t`, `h`, `e`, `r`, `e` and `</s>` from the prompt.
    let sampled = vec![11, 12, 5, 17, 11, 8, 15, 8, 20];
    let response = renderer.parse(&sampled)?;
    assert_eq!(response.content(), &[ContentPart::Text("hi there".to_string())]);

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
    let rendered = renderer.render(&conversation.with_message(response))?;
    assert_eq!(&rendered.tokens()[sampled_span.start..], &[18, 5, 17, 11, 8, 15, 8, 20]);

    Ok(())
}
```

The first prompt is the 34 tokens of `<s>`, the model settings block and the user message. Mistral 5 has no generation
prefix, so the model samples its response right after `[/INST]`. The response has nine tokens, which `Renderer::parse`
reads as the text `hi there` up to the stop token `</s>`.

`Message::with_sampled_tokens` keeps those nine tokens with the parsed message. The next prompt then holds them at
positions 34 to 42, where the first prompt ended, and `RenderedConversation::sampled_spans` reports that range. The user
message `Hi again` follows them.

The last assertion renders the parsed message without its sampled tokens. The renderer encodes the text `hi there`
again, and the tokenizer merges `h` and `i` into the token `hi` with identifier 18. The result has eight tokens for the
response, so it is not the context that the model sampled in. Remove `["h", "i"]` from the merges and that assertion
fails, because the tokenizer then has just one encoding of `hi there`, which is the sampled one.

## Sampled Tokens

A model can spell a response in more than one way. It can pick another encoding of the same text, as in the example, or
other whitespace in the arguments of a tool call. Rendering the parsed message again uses the one spelling of the
format, so the tokens can differ from the sampled ones. Two things then go wrong.

- The next prompt differs from the context that the model sampled its response in. A server cannot reuse the state that
  it cached for the conversation, and the model reads a history that it did not write.
- A training example supervises tokens that the model did not sample. In reinforcement learning, the rewards and log
  probabilities of a rollout belong to the sampled tokens.

Append each response as an assistant message with `Message::with_sampled_tokens`. If the model reached a stop token, the
next rendering starts with the original prompt followed by that exact response. The guarantee holds for valid
conversations that fit in the context when you keep the renderer, tool declarations and reasoning effort fixed, retain
every sampled response and give every tool result a non-empty name.

- `RenderedConversation::sampled_spans` gives the range of each response. All the tokens in it are supervised. Use the
  ranges to line up per-token values from sampling, such as log probabilities, with the rendered tokens.
- Keep the parsed message when possible. Gemma 4 uses its tool calls to name subsequent results. You can also retain a
  malformed response for training by attaching the sampled tokens to `Message::new(Role::Assistant)`.
- Authored assistant messages can render differently as the conversation grows. For example, Gemma 4 drops reasoning
  before the last user message. Inkling 2 and Muse Glimmer 1.5 search the whole conversation for the names of unnamed
  tool results, so reusing a call identifier can change a previous result.
- If sampling stops early, the renderer still preserves the sampled tokens. When another message follows, the renderer
  supplies the missing terminators as context. Neither a prompt nor another sampled response can follow unfinished
  tokens directly. Muse Glimmer 1.5 permits both after `<|eom|>` because the model continues its turn after that marker.
- Rendering rejects empty samples, identifiers outside the vocabulary, tokens after a stop token and messages after
  sampled tokens that end the conversation (e.g., `<eos>` in Gemma 4).

The documentation of each renderer describes where its format puts sampled tokens.

## Training and Scoring

`RenderedConversation::supervision` marks the tokens that a model learns to predict. The decoders in
[`ryft-models`][ryft-models] pack rendered conversations into batches and weight the loss with that mask, as its
[scoring example][scoring-example] shows.

[ryft-models]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-models/README.md
[ryft-tokenizers]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-tokenizers/README.md
[scoring-example]:
  https://github.com/eaplatanios/ryft/blob/main/crates/ryft-models/README.md#scoring-a-document-with-gemma-4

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
