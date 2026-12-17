# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/)
and this project adheres to [Semantic Versioning](https://semver.org/).

<!-- next-header -->
## [Unreleased] - Release Date

### Added

- Initial release.
- Added Inkling 2 Small and Small MXFP8 alongside Mini, and Gemma 4 E2B, E4B, 12B Unified, 26B-A4B and 31B.
- Added incremental decoding, selected predictions, tiled log probabilities, media encoders and companion models.
- Added native Gemma tokenization and chat rendering, incremental text decoding and bounded checkpoint reads.

### Changed

- Use `DecoderInputs` in place of the family-specific Inkling input type. Bind the configuration to the
  decoder weights and pass aligned `Targets` to the model for training. `DecoderInputs::pack` shifts supervision
  within documents and excludes media placeholders.
- Use `Error::Inkling2Configuration` for Inkling configuration errors and `JsonValue::try_from` when converting
  from a Serde JSON value.
- Inkling caches retain local windows. Rebuild them from the prefix. The experiment trainer checks the saved
  random seed and precision settings on restore and rejects older checkpoints without that metadata.

### Fixed

- Reject mismatched loss weights, incompatible parameter layouts, invalid active tokens and malformed configurations.
- Preserve literal text boundaries near control tokens and round JSON floats consistently with the chat templates.
