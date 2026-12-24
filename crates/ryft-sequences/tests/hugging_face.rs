//! Compare the public [`HuggingFaceTokenizer`] API with reference token sequences from published vocabularies.
//!
//! Set `RYFT_INKLING_2_RELEASE_DIRECTORY` and `RYFT_GEMMA_4_RELEASE_DIRECTORY` to the directories containing each
//! `tokenizer.json` and run `cargo test -p ryft-sequences --test hugging_face -- --ignored`.

use std::env::var;
use std::path::Path;

use pretty_assertions::assert_eq;
use ryft_sequences::tokenizers::{
    HuggingFaceTokenizer, SpecialTokenDecoding, SpecialTokenEncoding, TokenId, Tokenizer,
};

#[test]
#[ignore = "requires the Inkling 2 release directory in `RYFT_INKLING_2_RELEASE_DIRECTORY`"]
fn test_hugging_face_tokenizer_inkling_2_release_parity() {
    let directory = var("RYFT_INKLING_2_RELEASE_DIRECTORY").unwrap();
    let tokenizer = HuggingFaceTokenizer::from_file(Path::new(&directory).join("tokenizer.json")).unwrap();
    assert_eq!(tokenizer.vocabulary_size(), 200_058);

    // Reference identifiers from Hugging Face tokenizers for Inkling 2 Mini at revision
    // ed40e7da625f594fc9c4990f5f66be24873c22d7. Both modes agree for ordinary text.
    let cases: &[(&str, &[TokenId])] = &[
        ("", &[]),
        ("Hello, world!", &[32269, 11, 150770, 0]),
        (" leading and trailing spaces  ", &[154384, 149880, 162610, 279, 156465, 149859]),
        (
            "The quick brown fox jumps over the lazy dog's back; it's 12345 o'clock.",
            &[
                371, 157021, 161319, 220, 32329, 160581, 82, 150053, 149876, 161703, 153350, 6, 82, 150387, 26, 149921,
                6, 82, 220, 70904, 68358, 149896, 6, 4435, 13,
            ],
        ),
        (
            "def f(x):\n    return x ** 2  # squares\n\n\nprint(f(3.14159))\n",
            &[
                1719, 149983, 7, 87, 8, 25, 198, 149862, 150583, 149924, 197033, 220, 17, 220, 196994, 165839, 68019,
                1160, 7, 69, 7, 18, 13, 73388, 69022, 8, 8, 198,
            ],
        ),
        (
            "Tabs\tand\r\nCRLF line endings\r\n\r\n",
            &[51, 31029, 197, 276, 68247, 145969, 146283, 150264, 150255, 68607, 70392],
        ),
        (
            "naïve café déjà vu — “quoted” … ellipsis",
            &[1364, 5169, 290, 162389, 154919, 152684, 150220, 150060, 32112, 3791, 23068, 151105, 157916, 107201],
        ),
        (
            "日本語のテキストと中文文本、한국어 텍스트",
            &[
                90626, 22912, 6084, 2804, 2064, 3527, 3529, 6080, 114903, 18004, 18035, 6433, 91422, 27040, 220, 27239,
                86274,
            ],
        ),
        (
            "emoji 🙂🚀👩\u{200d}💻 and symbols ±×÷≈∞",
            &[40688, 220, 104523, 108185, 74269, 70363, 111037, 149880, 165269, 154811, 5209, 5177, 26276, 25183],
        ),
        (
            "MixedCASEWords HTTPServer camelCaseIdentifier snake_case_identifier",
            &[33110, 302, 147125, 103634, 198447, 52861, 220, 39907, 4474, 88051, 189771, 62, 1413, 62, 86530],
        ),
        (
            "1234567890 3.14 1e-5 0xDEADBEEF 1,000,000",
            &[
                70904, 81554, 91927, 15, 220, 18, 13, 68084, 220, 16, 68, 12, 20, 220, 15, 87, 145890, 145903, 146053,
                146221, 220, 16, 11, 68128, 11, 68128,
            ],
        ),
        (
            "I'm you're we've they'll it'd DON'T",
            &[40, 6, 76, 149941, 6, 261, 149961, 6, 290, 150051, 6, 359, 149921, 6, 67, 199445, 6, 51],
        ),
        ("    \n\n   \t  \n", &[149860, 68014, 149862, 197, 149865]),
        (
            "https://example.com/path?query=1&other=two#fragment",
            &[68713, 25, 145055, 1805, 13, 376, 14, 1448, 30, 35790, 28, 16, 5, 995, 28, 1286, 2, 34694],
        ),
        (
            "{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\",\"days\":3}}",
            &[
                90, 1, 930, 1, 25, 1, 832, 62, 30847, 1, 11, 1, 70747, 1, 25, 90, 1, 2958, 1, 25, 1, 3967, 1, 11, 1,
                70095, 1, 25, 18, 92, 92,
            ],
        ),
        (
            concat!(
                "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa aba",
                "babababababababababababababababababababababababababababababababababababababab"
            ),
            &[
                3642, 3642, 3642, 3642, 3642, 3642, 3642, 3642, 3642, 3642, 3642, 3642, 3642, 3642, 3642, 3642, 3642,
                3642, 3642, 3642, 3642, 3642, 3642, 3642, 3642, 3642, 3642, 3642, 3642, 3642, 3642, 3642, 3642, 3642,
                3642, 150189, 332, 332, 332, 332, 332, 332, 332, 332, 332, 332, 332, 332, 332, 332, 332, 332, 332, 332,
                332, 332, 332, 332, 332, 332, 332, 332, 332, 332, 332, 332, 332, 332, 332, 332, 332, 332, 332, 332,
                332,
            ],
        ),
        (
            "Ünïcödé ŠŤŘÍŇĞ Ελληνικά кириллица עברית العربية",
            &[
                5214, 77, 138472, 5176, 68096, 152229, 5287, 5337, 5199, 5321, 5280, 151001, 110549, 5367, 82530,
                156695, 118272, 111450, 152194, 117966, 168984,
            ],
        ),
    ];
    for &(text, ids) in cases {
        assert_eq!(tokenizer.encode_fragment(text, SpecialTokenEncoding::Parse), Ok(ids.to_vec()), "{text:?}");
        assert_eq!(tokenizer.encode_fragment(text, SpecialTokenEncoding::Literal), Ok(ids.to_vec()), "{text:?}");
        assert_eq!(tokenizer.decode(ids, SpecialTokenDecoding::Keep), Ok(text.to_string()), "{text:?}");
    }

    let text = "<|end_message|> looks like a special token <|unused_200054|>";
    let parsed = [200010, 155974, 150183, 149878, 151035, 152996, 220, 200054];
    let literal = [
        27, 91, 406, 62, 65752, 91, 29, 155974, 150183, 149878, 151035, 152996, 196982, 91, 130041, 62, 68058, 99363,
        91, 29,
    ];
    assert_eq!(tokenizer.encode_fragment(text, SpecialTokenEncoding::Parse), Ok(parsed.to_vec()));
    assert_eq!(tokenizer.encode_fragment(text, SpecialTokenEncoding::Literal), Ok(literal.to_vec()));
    assert_eq!(tokenizer.decode(&parsed, SpecialTokenDecoding::Keep), Ok(text.to_string()));
}

#[test]
#[ignore = "requires the Gemma 4 31B-IT release directory in `RYFT_GEMMA_4_RELEASE_DIRECTORY`"]
fn test_hugging_face_tokenizer_gemma_4_release_parity() {
    // Reference identifiers use Hugging Face tokenizers 0.22.2 and google/gemma-4-31B-it at revision
    // 439edf5652646a0d1bd8b46bfdc1d3645761a445, with add_special_tokens=False.
    let directory = var("RYFT_GEMMA_4_RELEASE_DIRECTORY").unwrap();
    let tokenizer = HuggingFaceTokenizer::from_file(Path::new(&directory).join("tokenizer.json")).unwrap();
    assert_eq!(tokenizer.vocabulary_size(), 262_144);

    let prompt = "<bos><|turn>user\nHello, world!<turn|>\n<|turn>model\n";
    let tokens = [2, 105, 2364, 107, 9259, 236764, 1902, 236888, 106, 107, 105, 4368, 107];
    assert_eq!(tokenizer.encode_fragment(prompt, SpecialTokenEncoding::Parse), Ok(tokens.to_vec()));
    assert_eq!(tokenizer.decode(&tokens, SpecialTokenDecoding::Keep), Ok(prompt.to_string()));
    assert_eq!(tokenizer.decode(&tokens, SpecialTokenDecoding::Skip), Ok("user\nHello, world!\nmodel\n".to_string()));
    assert_eq!(
        tokenizer.encode_sequence(prompt, SpecialTokenEncoding::Literal),
        Ok(vec![
            236820, 46757, 1798, 236909, 887, 236813, 2364, 107, 9259, 236764, 1902, 200322, 887, 111038, 107, 236820,
            236909, 887, 236813, 4368, 107,
        ]),
    );

    // The literal space and the space marker normalize to the same string.
    let tokens = [9952, 139, 8472, 1492, 255968, 107];
    assert_eq!(tokenizer.encode_sequence(" spaces   here▁now\t\n", SpecialTokenEncoding::Literal), Ok(tokens.to_vec()));
    assert_eq!(tokenizer.decode(&tokens, SpecialTokenDecoding::Keep), Ok(" spaces   here now\t\n".to_string()));

    // U+10FFFF is absent from the vocabulary and expands to four fallback tokens.
    let tokens = [144626, 155818, 33443, 482, 381, 429, 429];
    let text = "你好 👋 café\u{10ffff}";
    assert_eq!(tokenizer.encode_sequence(text, SpecialTokenEncoding::Literal), Ok(tokens.to_vec()));
    assert_eq!(tokenizer.decode(&tokens, SpecialTokenDecoding::Keep), Ok(text.to_string()));
}
