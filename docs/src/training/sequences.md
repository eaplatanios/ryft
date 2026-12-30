# Tokenizing Text and Conversations

Suppose you want a model to complete `rain` with `bow`. If the tokenizer turns `rainbow` into one token, there is no
position at which to ask the model for the completion. You will keep the two parts separate and build a _supervision
mask_, one Boolean per token that tells the training loop which predictions to score.

The `sequences` feature of `ryft` exposes [`ryft-sequences`][readme] as `ryft::sequences`. It runs on the host. You can
also depend on `ryft-sequences` alone and import the same types from `ryft_sequences`.

## Keeping the Prompt and Completion Separate

You can build a small byte pair encoding (BPE) tokenizer in memory without XLA or a model download. Add the dependency
to `Cargo.toml` and put the program in `src/main.rs`.

```toml
{{#include ../../generated/sequences-completion.toml}}
```

```rust
{{#include ../../examples/sequences/completion.rs:imports}}

{{#include ../../examples/sequences/completion.rs:main}}
```

Run `cargo run`. The text decodes to `rainbow` in both cases, but only the second encoding gives the completion its own
token.

```text
{{#include ../../examples/sequences/completion_output.txt}}
```

The first 256 entries in the vocabulary represent individual bytes. There are no special tokens, so the next three
identifiers are 256 for `rain`, 257 for `bow` and 258 for `rainbow`. The tokenizer looks up each match of its regular
expression as a whole before trying to merge smaller pieces. The pattern `(?s).+` matches the entire word. Be careful
when changing the pattern because the tokenizer drops text between matches.

[`SplitTokenEncoder`][split] calls the tokenizer separately on each side of the boundary you marked. Its last argument
selects the annotations whose boundaries to keep. Here the only annotation is the completion, so the function always
returns `true`.

## From Byte Ranges to Training Targets

An [`Alignment`][alignment] records which parts of the input contributed to each part of the output. Here the input
positions count UTF-8 bytes and the output positions count tokens. The position of a token in the sequence differs from
its identifier in the vocabulary.

| Text | Input bytes | Token position | Token identifier | Predict |
| --- | --- | --- | --- | --- |
| `rain` | `0..4` | 0 | 256 | `false` |
| `bow` | `4..7` | 1 | 257 | `true` |

`labels.project` follows the label on bytes `4..7` through the alignment. `Projection::Contained` selects tokens that
come entirely from those bytes. The only such token is at position 1, so the program sets `mask[1]` to `true`. You can
also trace a token back to its text. For example, `alignment.sources(&[1..2])?` returns a vector with one range,
`4..7`.

Change `|_| true` to `|_| false` to let the tokenizer merge across the label. The second encoding now also gives
`[258]`, and the mask becomes `[false]`. Changing the projection to `Overlapping` would select the whole word, including
the prompt. Restore the split to train on the completion alone.

For next-token prediction, the model reads token 256 at position 0 and predicts token 257 at position 1. Pair the
prediction at position 0 with `mask[1]`. For a longer sequence, use `&tokens[..tokens.len() - 1]` as inputs and
`&tokens[1..]` as targets. Keep the mask aligned with the targets by taking `&mask[1..]`. Skip sequences with fewer than
two tokens or no supervised target.

When [packing sentences into rows](datasets.md#packing-sentences-into-rows), keep the tokens and their masks together.
Give padding a weight of zero and exclude the prediction from the last token of one document to the first of the next.
If documents must be independent, the attention rule also has to prevent each document from reading earlier ones.

## Using a Model's Tokenizer

Load the tokenizer that comes with the model. Use `HuggingFaceTokenizer::from_file` for `tokenizer.json` or
`TekkenTokenizer::from_file` for `tekken.json`. Both implement [`Tokenizer`][tokenizer], so you can pass either to the
same split encoder. Load it once and reuse it across documents.

- For user text, use `SpecialTokenEncoding::Literal` so a string that spells a special token stays ordinary text. Check
  that the tokenizer marks the template's control strings as special. You can register missing markers with
  `HuggingFaceTokenizer::with_special_tokens`. Reserve `Parse` for trusted text containing intentional markers.
- For independent documents, use `BatchTokenEncoder`. The result stores token identifiers in one buffer and gives you
  the offsets of each document. Equal adjacent offsets indicate an empty document. To encode documents in parallel,
  enable `parallel` on `ryft-sequences` and choose a worker count with [`with_workers`][workers].
- For chunks of one document, use `Tokenizer::encoder`. Call `process` for each chunk and `finish` at the end. The
  encoder can wait for more text because `rain` and `bow` arriving in separate chunks can still form one token. A
  streaming decoder may likewise wait for all the bytes of a character before emitting it.

## Training on Conversations

For chat, the model's template determines where a reply begins. A [`Renderer`][renderer] adds the role markers and other
special tokens of that template. Choose the renderer and template that match the release. For example, the [Mistral 5
example][mistral] pairs `MistralRenderer` with `MistralTemplate::V5` and includes a tokenizer you can run without
downloading any files.

1. Put the question and answer in a `Conversation` as messages with roles `Role::User` and `Role::Assistant`.
2. Call `render` to get a `RenderedConversation`. Use its `tokens()` and `supervision()` in place of `tokens` and `mask`
   above. To see which message contributed each token, call `render_with_alignment` instead.
3. To ask for a new answer, leave out the assistant's message and call `render_prompt`. The renderer includes the
   generation prefix if the format needs one. Subtract the prompt length from `maximum_sequence_length()` to find how
   many tokens still fit.
4. Pass that prompt to `response_parser` and feed the parser the tokens your model samples. It can return text and tool
   calls as they arrive. Keeping the prompt lets the parser continue a reply that was already in progress.

## Sharing a Prompt Across Completions

Suppose `rain` has two possible completions, `bow` and `s`. With the same vocabulary and split as before, the sequences
are `[256, 257]` and `[256, 115]`. Insert the prompt once into a [`Tree`][tree] and add each completion as a child of
that prompt. The [tree example][tree-example] shows how to arrange the nodes in a single buffer with `Tree::layout`.

| Buffer index | Text | Position in its sequence | Index that predicts it |
| --- | --- | --- | --- |
| 0 | `rain` | 0 | None |
| 1 | `bow` | 1 | 0 |
| 2 | `s` | 1 | 0 |

Both completions start at position 1. Use `layout.predecessors()` to pair both targets with the prediction at index 0.
Shifting the flat buffer by one would teach the model to predict `s` after `rainbow`. Use `layout.blocks()` to keep
each branch from attending to the other. If different branches later share a suffix, a [`Graph`][graph] can store
that suffix once. Call `unfold` to give each history its own copy before computing the layout.

[readme]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-sequences/README.md
[split]: ../api/ryft_sequences/tokenizers/struct.SplitTokenEncoder.html
[alignment]: ../api/ryft_sequences/alignments/struct.Alignment.html
[tokenizer]: ../api/ryft_sequences/tokenizers/trait.Tokenizer.html
[renderer]: ../api/ryft_sequences/renderers/trait.Renderer.html
[mistral]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-sequences/README.md#renderer-example
[workers]: ../api/ryft_sequences/tokenizers/batching/struct.BatchTokenEncoder.html#method.with_workers
[tree]: ../api/ryft_sequences/trees/struct.Tree.html
[tree-example]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-sequences/README.md#tree-example
[graph]: ../api/ryft_sequences/graphs/struct.Graph.html
