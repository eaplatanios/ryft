//! Time and memory benchmarks for encoding, rendering, parsing and querying sequences.
//!
//! Run `cargo bench -p ryft-sequences --bench sequences` for first and repeated calls on synthetic data. Add
//! `--features benchmark-allocations` for a separate memory report on repeated calls. See `benchmarks/USAGE.md` for
//! selecting a tokenizer, corpus and cache state.

mod tokenizers;

#[cfg(feature = "benchmark-allocations")]
mod allocations;

use std::collections::BTreeMap;
use std::env::args;
use std::fmt::Debug;
use std::hint::black_box;
use std::ops::Range;
use std::slice::from_ref;

#[cfg(not(feature = "benchmark-allocations"))]
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use ryft_sequences::{
    AlignmentBuilder, Annotations, ArgumentSyntax, Bytes, ContentPart, Conversation, GemmaResponseFormat,
    GlmResponseFormat, GlmTemplate, HuggingFaceTokenizer, InklingRenderer, InklingTemplate, JsonValue, Message,
    MessageBuilder, Projection, RenderedConversation, Renderer, ResponseDelta, ResponseTextParser, ResponseTokens,
    Role, SpecialTokenDecoding, SpecialTokenEncoding, StreamingProcessor, Tokenizer, Tokens, Tool, ToolCall,
    ToolCallArguments, ToolCallDelta, ToolResult, ValueDelta,
};

/// Special tokens that [`InklingRenderer`] needs.
const SPECIAL_TOKENS: [&str; 14] = [
    "<|message_user|>",
    "<|message_model|>",
    "<|message_system|>",
    "<|message_tool|>",
    "<|content_text|>",
    "<|content_image|>",
    "<|content_thinking|>",
    "<|content_xml|>",
    "<|content_invoke_tool_json|>",
    "<|content_invoke_tool_text|>",
    "<|content_tool_error|>",
    "<|end_message|>",
    "<|content_model_end_sampling|>",
    "<|unused_200054|>",
];

/// Text in several scripts. The tokenizer has a token for every word and encodes the emoji as separate bytes.
const MULTILINGUAL_TEXT: &str =
    "The weather is nice today. Сегодня хорошая погода. 今日は 天気が いいです。 الطقس جميل اليوم 🌤\n";

/// Measures `call` and prints a row of the report. Each cold call gets a new value from `prepare`, and the repeated
/// calls share one.
#[cfg(not(feature = "benchmark-allocations"))]
fn measure<V, O>(name: &str, prepare: impl Fn() -> V, call: impl Fn(&V) -> O) {
    let time = |value: &V| {
        let start = Instant::now();
        let output = black_box(call(black_box(value)));
        let elapsed = start.elapsed();

        // Release the output after reading the clock, so that the time excludes its deallocation.
        drop(output);
        elapsed
    };

    let median = |mut times: Vec<Duration>| {
        times.sort_unstable();
        times[times.len() / 2]
    };

    let cold = median((0..5).map(|_| time(&prepare())).collect());
    let value = prepare();

    time(&value);

    let start = Instant::now();
    let mut times = Vec::new();
    while times.len() < 5 || start.elapsed() < Duration::from_millis(250) {
        times.push(time(&value));
    }

    println!("{name:<40} {:>11.6} ms {:>11.6} ms", cold.as_secs_f64() * 1e3, median(times).as_secs_f64() * 1e3);
}

/// Warms the tokenizer before measuring memory use for the repeated case.
#[cfg(feature = "benchmark-allocations")]
fn measure<V, O>(name: &str, prepare: impl Fn() -> V, call: impl Fn(&V) -> O) {
    let value = prepare();
    call(&value);
    let memory = allocations::measure(|| call(&value));
    println!("{name:<40} {memory}");
}

/// Returns a byte-level definition with a token for every byte, for every prefix of the words of the inputs and for the
/// [`SPECIAL_TOKENS`].
fn definition() -> Value {
    let mut remapped = (256..).filter_map(char::from_u32);
    let spellings = (0..=u8::MAX)
        .map(|byte| match byte {
            b'!'..=b'~' | 0xa1..=0xac | 0xae..=0xff => char::from(byte).to_string(),
            _ => remapped.next().unwrap().to_string(),
        })
        .collect::<Vec<_>>();

    let mut vocabulary = spellings.iter().cloned().zip(0..).collect::<BTreeMap<_, _>>();
    let mut merges = Vec::new();
    let words = MULTILINGUAL_TEXT.split_whitespace().chain(["Hello", "there", "temperature", "forecast", "Paris"]);
    for word in words.flat_map(|word| [word.to_string(), format!(" {word}")]) {
        let mut prefix = spellings[usize::from(word.as_bytes()[0])].clone();
        for &byte in &word.as_bytes()[1..] {
            let merged = format!("{prefix}{}", spellings[usize::from(byte)]);
            let id = vocabulary.len();
            if !vocabulary.contains_key(&merged) {
                vocabulary.insert(merged.clone(), id);
                merges.push([prefix, spellings[usize::from(byte)].clone()]);
            }
            prefix = merged;
        }
    }

    let added_tokens = SPECIAL_TOKENS
        .iter()
        .zip(vocabulary.len()..)
        .map(|(content, id)| json!({"id": id, "content": content, "special": true}))
        .collect::<Vec<_>>();
    json!({
        "added_tokens": added_tokens,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": " ?[^\\s]+|\\s+"},
                    "behavior": "Isolated",
                    "invert": false,
                },
                {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
            ],
        },
        "decoder": {"type": "ByteLevel"},
        "model": {"type": "BPE", "vocab": vocabulary, "merges": merges},
    })
}

/// Loads the synthetic byte-level tokenizer for the default suite.
fn tokenizer() -> HuggingFaceTokenizer {
    HuggingFaceTokenizer::from_json(&definition().to_string()).unwrap()
}

/// Returns a renderer with a new [`tokenizer`].
fn renderer() -> InklingRenderer<HuggingFaceTokenizer> {
    InklingRenderer::new(tokenizer(), InklingTemplate::V2).unwrap()
}

/// Returns a named conversation for each kind of input that a renderer handles in its own way.
fn conversations() -> Vec<(&'static str, Conversation)> {
    let user = Message::text(Role::User, "Hello there");
    let answer = Message::text(Role::Assistant, "The weather is nice today.");
    let long_text = Message::text(Role::User, MULTILINGUAL_TEXT.repeat(2_000));
    let image = Message::new(Role::User).with_content_part(ContentPart::Image { token_count: 256 });

    let response = MULTILINGUAL_TEXT.repeat(8);
    let sampled = format!("<|message_model|><|content_text|>{response}<|end_message|><|content_model_end_sampling|>");
    let sampled = tokenizer().encode(&sampled, SpecialTokenEncoding::Parse).unwrap();

    // Use the same tokens for both responses. For the continuation, the caller supplies the first half of the text.
    let renderer = renderer();
    let history = Conversation::new(vec![user.clone()]);
    let prefix = Message::text(Role::Assistant, MULTILINGUAL_TEXT.repeat(4)).with_is_complete(false);
    let base = renderer.render_prompt(&history).unwrap();
    let prompt = renderer.render_prompt(&history.with_message(prefix)).unwrap();
    let start = prompt.tokens().len() - base.tokens().len();
    assert_eq!(&prompt.tokens()[base.tokens().len()..], &sampled[..start]);

    let response_tokens = ResponseTokens::from_prompts(&base, &prompt, sampled[start..].to_vec()).unwrap();
    let continued = Message::new(Role::Assistant).with_response_tokens(response_tokens);
    let sampled = Message::new(Role::Assistant).with_sampled_tokens(sampled);

    let arguments = r#"{"city":"Paris","days":[1,2,3],"options":{"units":["temperature","forecast"],"hourly":true}}"#;
    let call = ToolCall::new("get_forecast", JsonValue::parse(arguments).unwrap()).unwrap();
    let tool_messages = (0..200).flat_map(|index| {
        let id = format!("call_{index}");
        [
            user.clone(),
            Message::new(Role::Assistant).with_tool_call(call.clone().with_id(id.as_str())),
            Message::new(Role::Tool).with_tool_result(ToolResult::new(response.as_str()).with_call_id(id)),
            answer.clone(),
        ]
    });
    let tools = Conversation::new(tool_messages.collect());
    let tools = (0..8).fold(tools, |tools, index| {
        tools.with_tool(Tool::new(format!("get_forecast_{index}")).with_description("The temperature today"))
    });

    let parameters = JsonValue::parse(r#"{"type":"object","properties":{"city":{"type":"string"}}}"#).unwrap();
    let declarations = (0..512).fold(Conversation::default(), |conversation, index| {
        let tool = Tool::new(format!("forecast_{index}")).with_parameters(parameters.clone());
        conversation.with_tool(tool)
    });

    vec![
        ("short turns", Conversation::new(vec![[user.clone(), answer.clone()]; 2_000].concat())),
        ("multilingual", Conversation::new(vec![long_text, answer.clone()])),
        ("tool payloads", tools),
        ("tool declarations", declarations),
        ("continued response", Conversation::new(vec![[user.clone(), continued]; 500].concat())),
        ("sampled tokens", Conversation::new(vec![[user, sampled]; 500].concat())),
        ("media", Conversation::new(vec![[image, answer]; 1_000].concat())),
    ]
}

/// Returns a long Inkling text response and tool calls with different numbers of parts and arguments.
fn responses() -> [(&'static str, String); 5] {
    let call = r#"{"name":"get_forecast","args":{"city":"Paris","days":[1,2,3]}}"#;
    let nested = r#"{"name":"lookup","args":{"items":[{"city":"Z\u00fcrich","note":"a\n\uD83D\uDE00"},null]}}"#;
    let arguments = (0..128).map(|index| format!(r#""x{index}":1"#)).collect::<Vec<_>>().join(",");
    let many_arguments = format!(r#"{{"name":"echo","args":{{{arguments}}}}}"#);
    let calls = |payload: &str, count| {
        let block = format!("<|message_model|><|content_invoke_tool_json|>{payload}<|end_message|>");
        format!("{}<|content_model_end_sampling|>", block.repeat(count))
    };

    let text = MULTILINGUAL_TEXT.repeat(2_000);
    [
        ("text", format!("<|content_text|>{text}<|end_message|><|content_model_end_sampling|>")),
        ("one tool call", calls(call, 1)),
        ("tool calls", calls(call, 2_000)),
        ("128 arguments", calls(&many_arguments, 1)),
        ("nested JSON", calls(nested, 2_000)),
    ]
}

/// Consumes each result as it arrives. The last chunk completes the stop marker, so the flush returns the final
/// deltas or the collected message. Keeping only that result separates parser memory from a consumer's history.
fn stream_response<'a, Chunk: ?Sized + 'a, P: StreamingProcessor<Chunk>>(
    mut parser: P,
    mut chunks: impl DoubleEndedIterator<Item = &'a Chunk>,
) -> P::Output
where
    P::Error: Debug,
{
    let last = chunks.next_back().unwrap();
    for chunk in chunks {
        black_box(parser.process(chunk).unwrap());
    }
    parser.finish(last).unwrap()
}

/// Measures a growing string in a single Gemma call. Four ASCII characters per chunk split both quote markers.
fn measure_gemma() {
    let parser = || ResponseTextParser::new(GemmaResponseFormat::default());
    for size in [1, 4, 16, 64, 256, 1_024] {
        let text = "x".repeat(size * 1_024);
        let arguments = format!(r#"{{text:<|"|>{text}<|"|>}}"#);
        let prefix = "<|tool_call>call:echo";
        let response = format!("{prefix}{arguments}<tool_call|><|tool_response>");
        let inputs = response.as_bytes().chunks(4).map(|bytes| str::from_utf8(bytes).unwrap()).collect::<Vec<_>>();
        let chunks = || inputs.iter().copied();
        let name = format!("parse / Gemma / {size} KiB");

        // The opening quote ends at a chunk boundary. Check that the parser releases the very next chunk.
        let mut stream = parser();
        for chunk in chunks().take_while(|&chunk| chunk != "xxxx") {
            stream.process(chunk).unwrap();
        }
        assert_eq!(
            stream.process("xxxx").unwrap(),
            [ResponseDelta::ToolCall(ToolCallDelta::Value(ValueDelta::StringContent("xxxx".to_string())))],
        );
        let value = JsonValue::Object(vec![("text".to_string(), JsonValue::String(text))]);
        let call = ToolCall::new("echo", value).unwrap();
        let message = stream_response(parser().then(MessageBuilder::new()), chunks());
        assert_eq!(message, Some(Message::new(Role::Assistant).with_tool_call(call)));

        measure(&name, || (), |_| stream_response(parser(), chunks()));
        if size == 64 {
            let aligned = |_: &()| {
                let mut origins = None;
                let deltas = stream_response(parser().with_alignment(&mut origins), chunks());
                (deltas, origins.unwrap())
            };
            let annotated = |_: &()| {
                let mut annotations = None;
                let deltas = stream_response(parser().with_argument_annotations(&mut annotations), chunks());
                (deltas, annotations.unwrap())
            };

            assert_eq!(aligned(&()).1.source_extent(), response.len());
            let annotations = annotated(&()).1;
            let start = prefix.len();
            assert_eq!(annotations.extent(), response.len());
            assert_eq!(
                annotations.entries(),
                [(start..start + arguments.len(), ToolCallArguments::new(0, ArgumentSyntax::Native))],
            );

            measure(&format!("{name} / aligned"), || (), aligned);
            measure(&format!("{name} / annotated"), || (), annotated);
        }
    }
}

/// Lets the GLM parser reuse its delta buffer across chunks. Only the final batch leaves the parser by value.
fn stream_glm(chunks: &[&str], mut consume: impl FnMut(&[ResponseDelta])) -> Vec<ResponseDelta> {
    let mut parser = ResponseTextParser::new(GlmResponseFormat::new(GlmTemplate::V5_4, false));
    let (last, chunks) = chunks.split_last().unwrap();
    for chunk in chunks {
        parser.process_with(chunk, &mut consume).unwrap();
    }
    parser.finish(last).unwrap()
}

/// Separates the cost of splitting a long value across pushes from the cost of processing many field delimiters.
fn measure_glm() {
    let text = "x".repeat(4_096);
    let string = format!("<arg_key>text</arg_key><arg_value>{text}</arg_value>");
    let fields = |count| {
        (0..count)
            .map(|index| format!("<arg_key>x{index}</arg_key><arg_value>1</arg_value>"))
            .collect::<String>()
    };

    for (name, arguments, widths) in [
        ("4 KiB", string, &[1, 4, 128][..]),
        ("4 arguments", fields(4), &[4]),
        ("128 arguments", fields(128), &[4, 128]),
    ] {
        let response = format!("<tool_call>echo{arguments}</tool_call><|endoftext|>");
        let expected =
            ResponseTextParser::new(GlmResponseFormat::new(GlmTemplate::V5_4, false)).finish(&response).unwrap();

        for &width in widths {
            let chunks =
                response.as_bytes().chunks(width).map(|bytes| str::from_utf8(bytes).unwrap()).collect::<Vec<_>>();
            let mut actual = Vec::new();
            let last = stream_glm(&chunks, |deltas| actual.extend_from_slice(deltas));
            actual.extend(last);
            assert_eq!(actual, expected);

            let name = format!("parse / GLM / {name} / {width} B");
            measure(
                &name,
                || (),
                |_| {
                    stream_glm(&chunks, |deltas| {
                        black_box(deltas);
                    })
                },
            );
        }
    }
}

/// Returns the range of every single position in a sequence with `extent` positions.
fn positions(extent: usize) -> impl Iterator<Item = Range<usize>> {
    (0..extent).map(|position| position..position + 1)
}

/// Runs a selected corpus measurement or the full synthetic suite.
fn main() {
    let arguments = args().skip(1).filter(|argument| argument != "--bench").collect::<Vec<_>>();
    if !arguments.is_empty() {
        return tokenizers::run(&arguments);
    }

    #[cfg(not(feature = "benchmark-allocations"))]
    println!("{:<40} {:>14} {:>14}", "case", "cold", "repeated");

    let text = MULTILINGUAL_TEXT.repeat(2_000);
    measure("encode / multilingual", tokenizer, |tokenizer| {
        tokenizer.encode(&text, SpecialTokenEncoding::Literal).unwrap()
    });
    measure("encode / multilingual / aligned", tokenizer, |tokenizer| {
        tokenizer.encode_with_alignment(&text, SpecialTokenEncoding::Literal).unwrap()
    });
    measure("encode / multilingual / streamed", tokenizer, |tokenizer| {
        let mut encoder = tokenizer.encoder(SpecialTokenEncoding::Literal);
        let mut tokens = Vec::new();
        for chunk in text.split_inclusive(' ') {
            tokens.extend(encoder.process(chunk).unwrap());
        }
        tokens.extend(encoder.finish("").unwrap());
        tokens
    });

    let tokens = tokenizer().encode(&text, SpecialTokenEncoding::Literal).unwrap();
    measure("decode / multilingual", tokenizer, |tokenizer| {
        tokenizer.decode(&tokens, SpecialTokenDecoding::Keep).unwrap()
    });
    measure("decode / multilingual / aligned", tokenizer, |tokenizer| {
        tokenizer.decode_with_alignment(&tokens, SpecialTokenDecoding::Keep).unwrap()
    });

    let conversations = conversations();
    for (name, conversation) in &conversations {
        measure(&format!("render / {name}"), renderer, |renderer| renderer.render(conversation).unwrap());
        measure(&format!("render / {name} / aligned"), renderer, |renderer| {
            renderer.render_with_alignment(conversation).unwrap()
        });
    }

    let prompt = RenderedConversation::default();
    for (name, response) in responses() {
        let tokens = tokenizer().encode(&response, SpecialTokenEncoding::Parse).unwrap();
        let collect = |renderer: &InklingRenderer<_>, width| {
            let parser = renderer.response_parser(&prompt).unwrap();
            stream_response(parser.then(MessageBuilder::new()), tokens.chunks(width)).unwrap()
        };
        let expected = renderer().parse(&tokens).unwrap();
        assert_eq!(collect(&renderer(), 1), expected);

        measure(&format!("parse / {name}"), renderer, |renderer| renderer.parse(&tokens).unwrap());
        measure(&format!("parse / {name} / streamed"), renderer, |renderer| {
            stream_response(renderer.response_parser(&prompt).unwrap(), tokens.chunks(1))
        });
        measure(&format!("parse / {name} / collected"), renderer, |renderer| collect(renderer, 1));

        if name == "text" {
            assert_eq!(collect(&renderer(), 4), expected);
            measure("parse / text / streamed / 4 tokens", renderer, |renderer| {
                stream_response(renderer.response_parser(&prompt).unwrap(), tokens.chunks(4))
            });
        }
    }

    measure_gemma();
    measure_glm();

    // Build an alignment with the index that its first lookup by source creates, and look up every position.
    let encoded = tokenizer().encode_with_alignment(&text, SpecialTokenEncoding::Literal).unwrap();
    let alignment = encoded.alignment();
    measure(
        "alignment / build",
        || alignment,
        |alignment| {
            let mut builder = AlignmentBuilder::new();
            builder.add_alignment(alignment, 0, 0);
            let alignment =
                builder.build::<Bytes, Tokens>(alignment.source_extent(), alignment.target_extent()).unwrap();
            alignment.targets(from_ref(&(0..1)), Projection::Overlapping).unwrap();
            alignment
        },
    );
    measure(
        "alignment / bytes of each token",
        || alignment,
        |alignment| {
            let tokens = positions(alignment.target_extent());
            tokens.map(|token| alignment.sources(&[token]).unwrap().len()).sum::<usize>()
        },
    );
    measure(
        "alignment / tokens of each byte",
        || alignment,
        |alignment| {
            let bytes = positions(alignment.source_extent());
            bytes.map(|byte| alignment.targets(&[byte], Projection::Overlapping).unwrap().len()).sum::<usize>()
        },
    );

    // Up to 16 spans overlap at each byte, and every fourth byte follows a point.
    let entries = (0..text.len())
        .step_by(4)
        .flat_map(|start| [(start..(start + 64).min(text.len()), start), (start..start, start)])
        .collect::<Vec<_>>();
    measure(
        "annotations / new",
        || &entries,
        |entries| Annotations::<Bytes, _>::new(text.len(), entries.iter().cloned()).unwrap(),
    );
    let annotations = Annotations::<Bytes, _>::new(text.len(), entries).unwrap();
    measure(
        "annotations / spans at each byte",
        || &annotations,
        |annotations| (0..text.len()).map(|byte| annotations.spans_at(byte).unwrap().count()).sum::<usize>(),
    );
    measure(
        "annotations / points at each boundary",
        || &annotations,
        |annotations| (0..=text.len()).map(|boundary| annotations.points_at(boundary).unwrap().count()).sum::<usize>(),
    );
    measure(
        "annotations / project to tokens",
        || &annotations,
        |annotations| annotations.project(alignment, Projection::Overlapping).unwrap(),
    );

    // Look up the tokens of every message and the turn of every token.
    let rendered = renderer().render_with_alignment(&conversations[0].1).unwrap();
    measure(
        "short turns / tokens of each message",
        || rendered.alignment(),
        |alignment| {
            let messages = positions(alignment.source_extent());
            messages
                .map(|message| alignment.targets(&[message], Projection::Overlapping).unwrap().len())
                .sum::<usize>()
        },
    );
    measure(
        "short turns / turn of each token",
        || rendered.output().turns(),
        |turns| (0..turns.extent()).map(|token| turns.spans_at(token).unwrap().count()).sum::<usize>(),
    );
}
