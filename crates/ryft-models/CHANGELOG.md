# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/)
and this project adheres to [Semantic Versioning](https://semver.org/).

<!-- next-header -->
## [Unreleased] - Release Date

### Added

- Initial release with tokenizers, conversation renderers, and the Inkling 2 model family with the importer of its
  release checkpoints. Checkpoint reading, release manifests, and the packed NVFP4 and MXFP8 codecs live in
  `ryft-checkpoints`.
- Added incremental Inkling 2 decoding with a fixed-capacity `Inkling2Cache`, independent active rows and
  selected expert projections for single-row steps. `Inkling2Decoder::decode_step_with_append` lets callers
  supply the key and value update while reusing the ordinary decoder.
