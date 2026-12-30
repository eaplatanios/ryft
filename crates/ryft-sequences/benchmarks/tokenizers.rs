//! Measure one tokenizer workload at a time with explicit document boundaries and cache state.

use std::collections::HashSet;
use std::fs::read_to_string;
use std::hint::black_box;
use std::mem::take;
use std::num::NonZeroUsize;
use std::path::Path;
use std::slice::from_ref;

#[cfg(not(feature = "benchmark-allocations"))]
use std::time::Instant;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bitcannon::regexes::{CL100K, TEKKEN};
use serde_json::{Value, from_str, json, to_vec};
use sha2::{Digest, Sha256};

use ryft_sequences::{
    AlignedOutput, Alignment, BatchTokenEncoder, BytePairEncodingTokenizer, Bytes, HuggingFaceTokenizer,
    SpecialTokenEncoding, StreamingProcessor, TekkenTokenizer, TokenBatch, TokenId, Tokenizer, Tokens,
};

use super::{MULTILINGUAL_TEXT, definition};

#[cfg(feature = "benchmark-allocations")]
use super::allocations;

/// Configuration shared by the tokenizers. Input generation and splitting precede all trials.
struct Case<'o> {
    /// Encoding, loading or streaming workload.
    operation: &'o str,

    /// Treatment of special token strings.
    mode: SpecialTokenEncoding,

    /// Whether each encoding needs byte origins.
    aligned: bool,

    /// Text in input order, including any repeated documents.
    documents: Vec<String>,

    /// Schedule of the stream's cuts.
    chunking: &'o str,

    /// Size of the batch worker pool, or `None` for serial execution.
    workers: Option<NonZeroUsize>,

    /// Number of measurements.
    trials: usize,
}

impl<'o> Case<'o> {
    /// Parses the workload selectors described in USAGE.md.
    fn new(arguments: &'o [String]) -> Self {
        let operation = arguments[0].as_str();
        let mode = match arguments.get(5).map(String::as_str).unwrap_or("literal") {
            "parse" => SpecialTokenEncoding::Parse,
            "literal" => SpecialTokenEncoding::Literal,
            other => panic!("unknown mode {other}"),
        };

        let aligned = match arguments.get(6).map(String::as_str).unwrap_or("plain") {
            "plain" => false,
            "aligned" => true,
            other => panic!("unknown output {other}"),
        };

        let chunking = arguments.get(7).map(String::as_str).unwrap_or("word");
        let workers = arguments.get(8).map(|count| count.parse().expect("expected a positive worker count"));
        assert!(workers.is_none() || operation == "batch", "only batches use workers");
        assert!(workers.is_none() || cfg!(feature = "parallel"), "enable the `parallel` feature to use workers");

        let trials = arguments.get(4).map_or(5, |count| count.parse().expect("invalid trial count"));
        assert!(trials > 0, "trial count must be positive");
        assert!(!aligned || !matches!(operation, "load" | "stream"), "this operation has no aligned output");

        let count = arguments.get(3).map(|count| count.parse().expect("invalid document count"));
        let mut documents = match operation {
            "load" => Vec::new(),
            "first" => corpus(&arguments[2], Some(1)),
            "fresh" | "mixed" | "repeated" | "stream" | "batch" => corpus(&arguments[2], count),
            other => panic!("unknown operation {other}"),
        };

        if operation == "mixed" {
            for text in documents.iter_mut().step_by(2) {
                *text = "Hello there".to_owned();
            }
        } else if operation == "stream" {
            documents = vec![documents.concat()];
        }

        Self { operation, mode, aligned, documents, chunking, workers, trials }
    }

    /// Exercises a separate tokenizer before measuring so validation cannot warm the one under test.
    fn benchmark<I: Default, T: Tokenizer + Sync>(
        &self,
        inputs: impl Fn() -> I,
        load: impl Fn(I) -> T,
        mut report: Value,
    ) {
        if self.operation == "load" {
            // Move each trial's prepared ranks into the constructor. Creating the vectors belongs to the caller.
            report["tokens"] = json!(0);
            return self.measure(inputs, |input| load(take(input)), report);
        }

        let documents = &self.documents;
        let mut tokens = 0;
        let mut chunks = Vec::new();
        let mut expected = Vec::new();
        let mut digest = Sha256::new();

        {
            let tokenizer = load(inputs());
            for text in documents {
                let aligned = tokenizer.encode_with_alignment(text, self.mode).unwrap();
                let ids = tokenizer.encode(text, self.mode).unwrap();
                assert_eq!(ids, *aligned.output());
                tokens += ids.len();

                // Include lengths so that moving a token to the next document changes the digest.
                digest.update((ids.len() as u64).to_le_bytes());
                for &id in &ids {
                    digest.update((id as u64).to_le_bytes());
                }

                if self.operation == "batch" {
                    expected.push(aligned);
                } else if self.operation == "stream" {
                    chunks = split(text, self.chunking);

                    // Track the suffix after the last emitted token. A tokenizer may discard bytes without
                    // producing an ID, so this is an upper bound on the pending text.
                    let mut encoder = tokenizer.encoder(self.mode);
                    let mut emitted = Vec::new();
                    let mut read = 0usize;
                    let mut pending = 0;
                    let mut end = 0;
                    for chunk in &chunks {
                        read += chunk.len();
                        let ids = encoder.process(chunk).unwrap();
                        if !ids.is_empty() {
                            emitted.extend(ids);
                            let last = emitted.len() - 1..emitted.len();
                            let sources = aligned.alignment().sources(from_ref(&last)).unwrap();
                            end = sources.last().unwrap().end;
                        }
                        pending = pending.max(read.saturating_sub(end));
                    }
                    emitted.extend(encoder.finish("").unwrap());
                    assert_eq!(emitted, ids);
                    report["max_pending_bytes_upper_bound"] = json!(pending);
                }
            }
        }

        let prepare = || {
            let tokenizer = load(inputs());
            match self.operation {
                "repeated" => {
                    for text in documents {
                        tokenizer.encode(text, self.mode).unwrap();
                    }
                }
                "mixed" => {
                    tokenizer.encode("Hello there", self.mode).unwrap();
                }
                _ => (),
            }
            tokenizer
        };

        report["tokens"] = json!(tokens);
        report["token_ids_sha256"] = json!(STANDARD.encode(digest.finalize()));

        match self.operation {
            "first" if self.aligned => self.measure(
                prepare,
                |tokenizer| tokenizer.encode_with_alignment(&documents[0], self.mode).unwrap(),
                report,
            ),
            "first" => self.measure(prepare, |tokenizer| tokenizer.encode(&documents[0], self.mode).unwrap(), report),
            "stream" => {
                #[cfg(not(feature = "benchmark-allocations"))]
                {
                    let mut first = Vec::new();
                    for _ in 0..self.trials {
                        let tokenizer = load(inputs());
                        let start = Instant::now();
                        let mut encoder = tokenizer.encoder(self.mode);
                        let emitted = chunks.iter().any(|chunk| !encoder.process(chunk).unwrap().is_empty())
                            || !encoder.finish("").unwrap().is_empty();
                        first.push(emitted.then(|| start.elapsed().as_nanos() as u64));
                    }
                    report["first_output_ns"] = json!(first);
                }

                self.measure(
                    prepare,
                    |tokenizer| {
                        let mut encoder = tokenizer.encoder(self.mode);
                        let mut ids = Vec::new();
                        for chunk in &chunks {
                            ids.extend(encoder.process(chunk).unwrap());
                        }
                        ids.extend(encoder.finish("").unwrap());
                        ids
                    },
                    report,
                );
            }
            "batch" => {
                let tokenizer = prepare();
                let encoder = BatchTokenEncoder::new(&tokenizer);

                #[cfg(feature = "parallel")]
                if let Some(workers) = self.workers {
                    let encoder = startup(&mut report, "pool_startup", || encoder.with_workers(workers).unwrap());
                    return self.measure_batch(
                        expected,
                        || encoder.encode(documents, self.mode).unwrap(),
                        || encoder.encode_with_alignment(documents, self.mode).unwrap(),
                        report,
                    );
                }

                self.measure_batch(
                    expected,
                    || encoder.encode(documents, self.mode).unwrap(),
                    || encoder.encode_with_alignment(documents, self.mode).unwrap(),
                    report,
                );
            }
            _ if self.aligned => self.measure(
                prepare,
                |tokenizer| {
                    documents
                        .iter()
                        .map(|text| tokenizer.encode_with_alignment(text, self.mode).unwrap())
                        .collect::<Vec<_>>()
                },
                report,
            ),
            _ => self.measure(
                prepare,
                |tokenizer| documents.iter().map(|text| tokenizer.encode(text, self.mode).unwrap()).collect::<Vec<_>>(),
                report,
            ),
        }
    }

    /// Checks the first batch against independent calls and reuses the same encoder for every subsequent trial.
    fn measure_batch(
        &self,
        expected: Vec<AlignedOutput<Bytes, Tokens, Vec<TokenId>>>,
        encode: impl Fn() -> TokenBatch,
        encode_with_alignment: impl Fn() -> (TokenBatch, Vec<Alignment<Bytes, Tokens>>),
        mut report: Value,
    ) {
        {
            let (batch, alignments) = startup(&mut report, "first_batch", || {
                if self.aligned { encode_with_alignment() } else { (encode(), Vec::new()) }
            });

            assert_eq!(alignments.len(), if self.aligned { expected.len() } else { 0 });
            assert_eq!(batch.offsets().len(), expected.len() + 1);
            assert_eq!(batch.offsets()[0], 0);
            let mut offset = 0;
            for (index, encoded) in expected.into_iter().enumerate() {
                let (ids, alignment) = encoded.into_parts();
                assert_eq!(batch.document(index), Some(ids.as_slice()));
                assert_eq!(&batch.tokens()[offset..offset + ids.len()], ids);
                offset += ids.len();
                assert_eq!(batch.offsets()[index + 1], offset);
                if self.aligned {
                    assert_eq!(to_vec(&alignments[index]).unwrap(), to_vec(&alignment).unwrap());
                }
            }
            assert_eq!(batch.tokens().len(), offset);
        }

        if self.aligned {
            self.measure(|| (), |()| encode_with_alignment(), report);
        } else {
            self.measure(|| (), |()| encode(), report);
        }
    }

    /// Excludes preparation and result destruction from each trial.
    fn measure<T, O>(&self, prepare: impl Fn() -> T, call: impl Fn(&mut T) -> O, mut report: Value) {
        #[cfg(feature = "benchmark-allocations")]
        {
            let trials = (0..self.trials)
                .map(|_| {
                    let mut value = prepare();
                    allocations::measure(|| call(black_box(&mut value)))
                })
                .collect::<Vec<_>>();
            eprintln!("{} / {} / {}", self.operation, report["model"], trials[0]);
            report["memory"] = json!(trials);
        }

        #[cfg(not(feature = "benchmark-allocations"))]
        {
            let mut times = Vec::with_capacity(self.trials);
            for _ in 0..self.trials {
                let mut value = prepare();
                let start = Instant::now();
                let output = black_box(call(black_box(&mut value)));
                times.push(start.elapsed().as_nanos() as u64);

                // Keep the entire result alive until the clock stops.
                drop(output);
            }

            report["times_ns"] = json!(times);
            times.sort_unstable();
            let median = times[times.len() / 2];
            report["median_ns"] = json!(median);
            report["p95_ns"] = json!(times[(times.len() * 95).div_ceil(100) - 1]);
            eprint!("{} / {} / {:.3} µs", self.operation, report["model"], median as f64 / 1e3);

            if median > 0 {
                let seconds = median as f64 * 1e-9;
                let bytes = report["bytes"].as_u64().unwrap();
                let throughput = bytes as f64 / seconds / 1e6;
                report["mb_per_second"] = json!(throughput);
                report["tokens_per_second"] = json!(report["tokens"].as_u64().unwrap() as f64 / seconds);
                report["documents_per_second"] = json!(self.documents.len() as f64 / seconds);
                eprintln!(" / {throughput:.2} MB/s");
            } else {
                eprintln!(" / below timer resolution");
            }
        }

        println!("{report}");
    }
}

/// Measures a one-time cost while keeping the result available for validation or reuse.
fn startup<T>(report: &mut Value, name: &str, create: impl FnOnce() -> T) -> T {
    #[cfg(feature = "benchmark-allocations")]
    {
        // Keep the value alive so the growth includes everything needed by the caller.
        let mut value = None;
        report[format!("{name}_memory")] = allocations::measure(|| value = Some(create()));
        value.unwrap()
    }

    #[cfg(not(feature = "benchmark-allocations"))]
    {
        let start = Instant::now();
        let value = create();
        let elapsed = start.elapsed();
        report[format!("{name}_ns")] = json!(elapsed.as_nanos() as u64);
        value
    }
}

/// Generates independent documents or reads a saved array preserving all whitespace and empty entries.
fn corpus(name: &str, count: Option<usize>) -> Vec<String> {
    if let Some(bytes) = name.strip_prefix("code:") {
        let bytes = bytes.parse().expect("invalid byte count per document");
        return (0..count.unwrap_or(1))
            .map(|index| {
                let mut text = String::with_capacity(bytes);
                for line in 0.. {
                    if text.len() >= bytes {
                        break;
                    }
                    text.push_str(&format!("let value_{index}_{line} = values[{line}] + 1;\n"));
                }

                // ASCII keeps every byte length a valid prefix of the same document.
                text.truncate(bytes);
                text
            })
            .collect();
    }

    match name {
        "digits" => vec!["1 11 111 1111 11111 111111 1111111 11111111".repeat(256); count.unwrap_or(1)],
        "short" => vec!["Hello there".to_owned(); count.unwrap_or(1)],
        "empty" => vec![String::new(); count.unwrap_or(1)],
        "multilingual" => vec![MULTILINGUAL_TEXT.repeat(128); count.unwrap_or(1)],
        "long" => vec!["a".repeat(32768); count.unwrap_or(1)],
        "synthetic" => (0..count.unwrap_or(64))
            .map(|index| {
                let mut text = format!("Hello there {index}. {MULTILINGUAL_TEXT}");
                for row in 0..32 {
                    let seed = (index as u64).wrapping_mul(32).wrapping_add(row).wrapping_mul(0x9e3779b97f4a7c15);
                    text.push_str(&format!(
                        "let user_{seed:x} = {{\"id\": {seed}}};\t cafe\u{301} <|message_user|>\r\n"
                    ));
                }
                text
            })
            .collect(),
        path => {
            let contents = read_to_string(path).unwrap_or_else(|error| panic!("{path}: {error}"));
            let mut texts: Vec<String> = if path.ends_with(".json") {
                from_str(&contents).unwrap_or_else(|error| panic!("{path}: expected a string array: {error}"))
            } else {
                vec![contents]
            };
            if let Some(count) = count {
                assert!(count <= texts.len(), "requested more documents than the corpus contains");
                texts.truncate(count);
            }
            texts
        }
    }
}

/// Splits a continuous stream at valid scalar boundaries, preserving separators.
fn split<'o>(mut text: &'o str, chunking: &str) -> Vec<&'o str> {
    if chunking == "word" {
        return text.split_inclusive(char::is_whitespace).collect();
    }

    let widths: &[usize] = match chunking {
        "scalar" => &[1],
        "fixed" => &[128],
        "irregular" => &[1, 17, 3, 251, 32],
        other => panic!("unknown chunk schedule {other}"),
    };

    let mut chunks = Vec::new();
    for &width in widths.iter().cycle() {
        if text.is_empty() {
            break;
        }
        let end = text.char_indices().nth(width).map_or(text.len(), |(index, _)| index);
        chunks.push(&text[..end]);
        text = &text[end..];
    }

    chunks
}

/// Returns the ordinary entries in rank order and the special strings in ID order.
fn ranked_inputs() -> (Vec<Vec<u8>>, Vec<String>) {
    let mut ranks = (0..=u8::MAX).map(|byte| vec![byte]).collect::<Vec<_>>();
    for word in ["Hello", " there", "The", " weather", " today", "let", " user", " café", "123"] {
        for length in 2..=word.len() {
            let prefix = word.as_bytes()[..length].to_vec();
            if !ranks.contains(&prefix) {
                ranks.push(prefix);
            }
        }
    }
    (ranks, vec!["<|message_user|>".to_owned()])
}

/// Generates the Tekken fixture from the ordered bytes used for direct construction.
fn tekken() -> Value {
    let (ranks, special_tokens) = ranked_inputs();
    let vocabulary = ranks
        .into_iter()
        .enumerate()
        .map(|(rank, bytes)| json!({"rank": rank, "token_bytes": STANDARD.encode(bytes)}))
        .collect::<Vec<_>>();
    json!({
        "config": {"pattern": TEKKEN, "default_vocab_size": vocabulary.len() + 1, "default_num_special_tokens": 1},
        "special_tokens": [{"rank": 0, "token_str": special_tokens[0]}],
        "vocab": vocabulary,
    })
}

/// Runs a selected workload and reports input digests alongside its raw samples.
pub(super) fn run(arguments: &[String]) {
    assert!((3..=9).contains(&arguments.len()), "see benchmarks/USAGE.md for arguments");
    let case = Case::new(arguments);
    let model = arguments[1].as_str();
    let json = match model {
        "synthetic" => definition().to_string(),
        "single" | "double" | "triple" | "unbounded" => {
            let mut definition = definition();

            // Include direct matches that expose differences in the digit grouping of the four grammars.
            let start = definition["model"]["vocab"].as_object().unwrap().len()
                + definition["added_tokens"].as_array().unwrap().len();
            for (id, token) in (start..).zip(["11", "111", "1111"]) {
                definition["model"]["vocab"][token] = json!(id);
            }

            definition["model"]["ignore_merges"] = json!(true);

            let digits = match model {
                "single" => "",
                "double" => "{1,2}",
                "triple" => "{1,3}",
                _ => "+",
            };

            definition["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] =
                json!(CL100K.replace("{1,3}", digits));
            definition.to_string()
        }
        "tekken" | "ranked" => tekken().to_string(),
        path => read_to_string(path).unwrap_or_else(|error| panic!("{path}: {error}")),
    };

    let mut seen = HashSet::new();
    let mut repeated = 0;
    for text in &case.documents {
        if !seen.insert(text) {
            repeated += text.len();
        }
    }

    let bytes = match (case.operation, model) {
        ("load", "ranked") => {
            let (ranks, specials) = ranked_inputs();
            TEKKEN.len() + ranks.iter().map(Vec::len).sum::<usize>() + specials.iter().map(String::len).sum::<usize>()
        }
        ("load", _) => json.len(),
        _ => case.documents.iter().map(String::len).sum(),
    };

    let mut report = json!({
        "arguments": arguments,
        "operation": case.operation,
        "mode": format!("{:?}", case.mode),
        "aligned": case.aligned,
        "model": model,
        "corpus": arguments[2],
        "generator": 1,
        "model_sha256": STANDARD.encode(Sha256::digest(&json)),
        "documents_sha256": STANDARD.encode(Sha256::digest(to_vec(&case.documents).unwrap())),
        "bytes": bytes,
        "documents": case.documents.len(),
        "repeated_documents": case.documents.len() - seen.len(),
        "repeated_bytes": repeated,
        "threads": case.workers.map_or(1, NonZeroUsize::get),
    });

    if model == "ranked" {
        report["backend"] = json!("BytePairEncoding");
        case.benchmark(
            ranked_inputs,
            |(ranks, specials)| BytePairEncodingTokenizer::from_ranks(ranks, TEKKEN, specials).unwrap(),
            report,
        );
    } else if model == "tekken" || Path::new(model).ends_with("tekken.json") {
        report["backend"] = json!("Tekken");
        case.benchmark(|| json.as_str(), |json| TekkenTokenizer::from_json(json).unwrap(), report);
    } else {
        report["backend"] = json!("HuggingFace");
        case.benchmark(|| json.as_str(), |json| HuggingFaceTokenizer::from_json(json).unwrap(), report);
    }
}
