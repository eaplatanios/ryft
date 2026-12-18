# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/)
and this project adheres to [Semantic Versioning](https://semver.org/).

<!-- next-header -->
## [Unreleased] - Release Date

### Added

- Use `Inkling2Model::extend_with_taps` to retain drafter inputs while advancing the target cache.
- Initial release.
- Added Inkling 2 Small and Small `MXFP8` alongside Mini, and Gemma 4 E2B, E4B, 12B Unified, 26B-A4B and 31B.
- Added incremental decoding, selected predictions, tiled log probabilities, media encoders and companion models.
- Added native Gemma tokenization and chat rendering, incremental text decoding and bounded checkpoint reads.

### Changed

- Scan long attention inputs in blocks and recompute scores during differentiation to reduce peak memory.
  Generic text decoder callers should replace `ArrayOperations + TopK` with `ryft_models::DecoderOperations`.
- Stream Gemma image resizing to reduce peak memory.
- Import model components from `ryft_models::inkling` or `ryft_models::gemma`. Versioned functions include
  `export_inkling_2_decoder` and `export_gemma_4_decoder`. The `ryft` package now owns the
  `models_inkling_2_import` example.
- Call `logits`, `logits_with_diagnostics`, `loss` and `decode_step` on the bound `Inkling2Model`. Use
  `hidden_states_with_taps` and `project` for image-conditioned logits. The same states can feed the drafter.
- Set `RYFT_MODELS_INKLING_2_RELEASE_DIRECTORY` and `RYFT_MODELS_GEMMA_4_RELEASE_DIRECTORY` for release tests.
- Use `DecoderInputs` in place of the family-specific Inkling input type. Bind the configuration to the
  decoder weights and pass aligned `Targets` to the model for training. `DecoderInputs::pack` shifts supervision
  within documents and excludes media placeholders.
- Use `Error::Inkling2Configuration` for Inkling configuration errors and `JsonValue::try_from` when converting
  from a Serde JSON value.
- Inkling caches retain local windows. Rebuild them from the prefix. The experiment trainer checks the saved
  random seed and precision settings on restore and rejects older checkpoints without that metadata.

### Fixed

- Preserve small log probabilities and gradients for dominant predictions. Exclude ignored logits before computing loss.
- Keep Inkling router gradients finite for tiny scores and exclude inactive routes from block-scaled weight gradients.
- Match Gemma audio rounding in BF16 and isolate padded embedding rows from valid predictions.
- Resolve added start tokens and respect added-token matching order in the Hugging Face tokenizer.
- Keep block-scaled rounding streams distinct across steps and layer visits. Resuming block-scaled training
  requires a checkpoint that identifies the rounding scheme.
- Exclude padding from expert routing and Gemma embedding lookup gradients. Reject incompatible assistant caches.
- Decode added byte-level tokens consistently and require unambiguous IDs for parallel Gemma tool responses.
- Reject mismatched loss weights, incompatible parameter layouts, invalid active tokens and malformed configurations.
- Preserve literal text boundaries near control tokens and round JSON floats consistently with the chat templates.
