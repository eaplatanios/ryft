//! Time and memory benchmark for encoding, rendering and querying sequences, with and without alignments.
//!
//! The ordinary, aligned and streamed cases of an operation process the same input, and a stream receives one word at
//! a time. All inputs are synthetic, so the benchmark needs no release files. Each row of the report has the following
//! columns:
//!
//!   - `cold`: Median time of the first call with a new tokenizer, whose caches are still empty. The cases without a
//!     tokenizer have no caches to fill.
//!   - `repeated`: Median time of the calls after that.
//!   - `allocations`: Number of allocations of a repeated call.
//!   - `peak`: Most memory that a repeated call holds at once.
//!   - `retained`: Memory that the result of the call keeps, which includes the tables of its alignment.
//!
//! Use `cargo bench -p ryft-sequences --bench sequences` to run it, which takes about ten seconds.

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::BTreeMap;
use std::hint::black_box;
use std::ops::Range;
use std::slice::from_ref;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use serde_json::json;

use ryft_sequences::{
    AlignmentBuilder, Annotations, Bytes, ContentPart, Conversation, HuggingFaceTokenizer, Inkling2Renderer, JsonValue,
    Message, Projection, Renderer, Role, SpecialTokenDecoding, SpecialTokenEncoding, StreamingProcessor, Tokenizer,
    Tokens, Tool, ToolCall,
};

/// Special tokens that [`Inkling2Renderer`] needs.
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

/// Allocator that counts the memory in use, for the memory columns of the report.
struct CountingAllocator;

/// Number of allocations so far.
static ALLOCATION_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Number of allocated bytes.
static ALLOCATED_SIZE: AtomicUsize = AtomicUsize::new(0);

/// Largest value of [`ALLOCATED_SIZE`] since [`measure`] last reset it.
static PEAK_ALLOCATED_SIZE: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

// SAFETY: Every function forwards its arguments to `System`, which upholds the contract of `GlobalAlloc`. The counters
// do not allocate.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count_allocation(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        ALLOCATED_SIZE.fetch_sub(layout.size(), Ordering::Relaxed);
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATED_SIZE.fetch_sub(layout.size(), Ordering::Relaxed);
        count_allocation(new_size);
        unsafe { System.realloc(pointer, layout, new_size) }
    }
}

/// Counts an allocation of `size` bytes.
fn count_allocation(size: usize) {
    ALLOCATION_COUNT.fetch_add(1, Ordering::Relaxed);
    let allocated = ALLOCATED_SIZE.fetch_add(size, Ordering::Relaxed) + size;
    PEAK_ALLOCATED_SIZE.fetch_max(allocated, Ordering::Relaxed);
}

/// Measures `call` and prints a row of the report. Each cold call gets a new value from `prepare`, and the repeated
/// calls share one.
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

    let count = ALLOCATION_COUNT.load(Ordering::Relaxed);
    let size = ALLOCATED_SIZE.load(Ordering::Relaxed);
    PEAK_ALLOCATED_SIZE.store(size, Ordering::Relaxed);

    let output = black_box(call(&value));
    let count = ALLOCATION_COUNT.load(Ordering::Relaxed) - count;
    let peak = PEAK_ALLOCATED_SIZE.load(Ordering::Relaxed) - size;
    let retained = ALLOCATED_SIZE.load(Ordering::Relaxed) - size;

    // The output has to stay alive until its memory is counted.
    drop(output);

    println!(
        "{name:<40} {:>9.3} ms {:>9.3} ms {count:>11} {:>9.1} KiB {:>9.1} KiB",
        cold.as_secs_f64() * 1e3,
        median(times).as_secs_f64() * 1e3,
        peak as f64 / 1024.0,
        retained as f64 / 1024.0,
    );
}

/// Returns a byte-level tokenizer with a token for every byte, for every prefix of the words of the inputs and for the
/// [`SPECIAL_TOKENS`].
fn tokenizer() -> HuggingFaceTokenizer {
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
    let definition = json!({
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
    });
    HuggingFaceTokenizer::from_json(&definition.to_string()).unwrap()
}

/// Returns a renderer with a new [`tokenizer`].
fn renderer() -> Inkling2Renderer<HuggingFaceTokenizer> {
    Inkling2Renderer::new(tokenizer()).unwrap()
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
    let sampled = Message::new(Role::Assistant).with_sampled_tokens(sampled);

    let arguments = r#"{"city":"Paris","days":[1,2,3],"options":{"units":["temperature","forecast"],"hourly":true}}"#;
    let call = ToolCall::new("get_forecast", JsonValue::parse(arguments).unwrap()).unwrap();
    let tool_messages = (0..200).flat_map(|index| {
        let id = format!("call_{index}");
        [
            user.clone(),
            Message::new(Role::Assistant).with_tool_call(call.clone().with_id(id.as_str())),
            Message::text(Role::Tool, response.as_str()).with_tool_call_id(id),
            answer.clone(),
        ]
    });
    let tools = Conversation::new(tool_messages.collect());
    let tools = (0..8).fold(tools, |tools, index| {
        tools.with_tool(Tool::new(format!("get_forecast_{index}")).with_description("The temperature today"))
    });

    vec![
        ("short turns", Conversation::new(vec![[user.clone(), answer.clone()]; 2_000].concat())),
        ("multilingual", Conversation::new(vec![long_text, answer.clone()])),
        ("tool payloads", tools),
        ("sampled tokens", Conversation::new(vec![[user, sampled]; 500].concat())),
        ("media", Conversation::new(vec![[image, answer]; 1_000].concat())),
    ]
}

/// Returns the range of every single position in a sequence with `extent` positions.
fn positions(extent: usize) -> impl Iterator<Item = Range<usize>> {
    (0..extent).map(|position| position..position + 1)
}

fn main() {
    println!(
        "{:<40} {:>12} {:>12} {:>11} {:>13} {:>13}",
        "case", "cold", "repeated", "allocations", "peak", "retained",
    );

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
