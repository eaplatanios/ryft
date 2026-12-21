<p align="center">
  <img
    src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-tokenizers-wordmark.svg"
    alt="ryft-tokenizers" width="575">
</p>

---

<p align="center">
  Tokenizers for Language Models in Ryft
</p>

---

<p align="center">
  <a href="https://github.com/eaplatanios/ryft/actions/workflows/ci.yaml"><img
    src="https://github.com/eaplatanios/ryft/actions/workflows/ci.yaml/badge.svg?branch=main" alt="CI on main"></a>
  <a href="https://crates.io/crates/ryft-tokenizers"><img
    src="https://img.shields.io/crates/v/ryft-tokenizers.svg" alt="Crates.io"></a>
  <a href="https://docs.rs/ryft-tokenizers"><img
    src="https://docs.rs/ryft-tokenizers/badge.svg" alt="API Reference"></a>
  <a href="https://platanios.ai/ryft/"><img
    src="https://img.shields.io/badge/guide-platanios.ai%2Fryft-blue" alt="Guide"></a>
</p>

`ryft-tokenizers` encodes text as a sequence of token identifiers (i.e., `TokenId`, an alias for `usize`) and decodes
the identifiers back into text. It implements byte pair encoding (BPE) for two file formats. `HuggingFaceTokenizer`
reads `tokenizer.json` and `TekkenTokenizer` reads `tekken.json`. Both implement `Tokenizer`, so the same code can
encode text, look up vocabulary entries and decode a stream of tokens with either format. You can use this crate
independently of the rest of Ryft.

Use `Tokenizer::encode_fragment` for text inside a larger input, such as a message in a conversation. Use
`Tokenizer::encode_sequence` for a complete input, such as a standalone prompt. It applies the tokenizer's
single-sequence template, if any.

Both functions take a `SpecialTokenEncoding` argument. Pass `SpecialTokenEncoding::Literal` for user input so that a
string spelling a special token stays ordinary text. Pass `SpecialTokenEncoding::Parse` to recognize special tokens in
trusted text.

Pass `SpecialTokenDecoding::Keep` to `Tokenizer::decode` or `Tokenizer::decoder` to include special token strings in the
decoded text. Pass `SpecialTokenDecoding::Skip` to omit them.

## Example

This example defines a small `tokenizer.json` in memory. Its vocabulary has the characters `a`, `b`, `c`, `<`, `s` and
`>`, the byte level space `Ġ`, and the merged tokens `ab` and `abc`. The special token `<s>` has identifier 9.

Ryft includes `ryft::tokenizers` by default. This example uses only the `tokenizers` feature, so you can skip XLA. Run
`cargo add ryft --no-default-features --features tokenizers` in a Cargo project, put the following code in `src/main.rs`
and run `cargo run`.

```rust
use ryft::tokenizers::{HuggingFaceTokenizer, SpecialTokenDecoding, SpecialTokenEncoding, Tokenizer};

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

    let fragment = tokenizer.encode_fragment("abc", SpecialTokenEncoding::Literal)?;
    assert_eq!(fragment, vec![5]);

    let sequence = tokenizer.encode_sequence("abc", SpecialTokenEncoding::Literal)?;
    assert_eq!(sequence, vec![9, 5]);

    let parsed = tokenizer.encode_fragment("abc ab<s>", SpecialTokenEncoding::Parse)?;
    assert_eq!(parsed, vec![5, 3, 4, 9]);
    assert_eq!(tokenizer.decode(&parsed, SpecialTokenDecoding::Keep)?, "abc ab<s>");
    assert_eq!(tokenizer.decode(&parsed, SpecialTokenDecoding::Skip)?, "abc ab");

    let literal = tokenizer.encode_fragment("abc ab<s>", SpecialTokenEncoding::Literal)?;
    assert_eq!(literal, vec![5, 3, 4, 6, 7, 8]);
    assert_eq!(tokenizer.decode(&literal, SpecialTokenDecoding::Skip)?, "abc ab<s>");

    let bytes = tokenizer.token_bytes(3).unwrap();
    assert_eq!(bytes, "Ġ".as_bytes());
    assert_eq!(tokenizer.token_ids_for_bytes(bytes).collect::<Vec<_>>(), vec![3]);
    assert_eq!(tokenizer.decode(&[3], SpecialTokenDecoding::Keep)?, " ");

    Ok(())
}
```

The fragment `abc` encodes as one token with identifier 5. The template in `post_processor` prepends `<s>` to a complete
sequence, so `encode_sequence` returns `[9, 5]`. The template inserts the same start token with either `Literal` or
`Parse`. Without a template, as in Tekken, `encode_sequence` returns the same identifiers as `encode_fragment` with the
same arguments.

With `Parse`, the tokenizer first finds `<s>` and gives it identifier 9. It encodes the remaining `abc ab` as one piece.
The byte level alphabet spells the space as `Ġ`, so the piece starts as the symbols `a`, `b`, `c`, `Ġ`, `a` and `b`.
Merging repeatedly joins the adjacent pair with the lowest rank. The first merge turns both `a b` pairs into `ab`, and
the second turns the first `ab c` into `abc`, which leaves `[5, 3, 4]`. Decoding with `Keep` restores the final `<s>`.
Decoding with `Skip` drops it.

With `Literal`, `<s>` is ordinary text and becomes the three tokens `<`, `s` and `>`. Decoding returns it unchanged even
when skipping special tokens, because none of these identifiers is special. Remove `["ab", "c"]` from the merges and
`abc` no longer forms, so the parsed fragment becomes `[4, 2, 3, 4, 9]`.

## Loading a Tokenizer

Use `HuggingFaceTokenizer::from_file` for a `tokenizer.json` with a byte level alphabet or Unicode characters with byte
fallback. The Hugging Face [`tokenizers` crate](https://crates.io/crates/tokenizers) encodes ordinary text. Ryft
preserves the identifiers in the file, including gaps, and handles added tokens, sequence templates and streaming
decoding. Load a tokenizer once and reuse it across inputs to share its vocabulary, merge tables and encoding cache.

Use `TekkenTokenizer::from_file` for a `tekken.json` that assigns a rank to each ordinary byte string. Both loaders
distinguish malformed definitions (`TokenizerError::InvalidDefinition`) from unsupported features
(`TokenizerError::UnsupportedDefinition`), such as dropout in a Hugging Face definition.

## Looking Up Tokens

Use `token` and `token_id` to look up a vocabulary string by identifier or vice versa. Use `token_bytes` to borrow the
bytes of an entry. In the example, token 3 has the UTF-8 bytes of `Ġ` and decodes to a space. A Tekken token can hold
just the first byte of a character, in which case `token` returns `None` and `token_bytes` still returns that byte.

`token_ids_for_bytes` returns every identifier with exactly those bytes. For example, in a Unicode BPE vocabulary with
byte fallback, both `A` and `<0x41>` represent the byte `0x41`. Looking up `b"A"` returns both identifiers. Use
`token_id("<0x41>")` if you need the fallback token specifically.

## Decoding a Stream

Call `Tokenizer::decoder` once per stream and pass each new chunk of identifiers to `TokenDecoder::decode`. A character
can span several tokens, so a chunk can yield no text. Append the result of `TokenDecoder::finish` after the last chunk.
Together, the chunks give the same text as `Tokenizer::decode` on the complete sequence.

If `T` implements `Tokenizer`, so do `&T`, `Box<T>`, `Rc<T>` and `Arc<T>`. Use `Rc<T>` to share a tokenizer on one
thread or `Arc<T>` to share a thread-safe tokenizer across threads.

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
