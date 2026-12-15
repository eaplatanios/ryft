# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/)
and this project adheres to [Semantic Versioning](https://semver.org/).

<!-- next-header -->
## [Unreleased] - Release Date

### Added

- Added `inkling2_decode --greedy-steps` for serial validation of device feedback, changing active rows and
  cancellation. Use `--prompt` with the release tokenizer or `--refresh-output` to change projection weights.
- Initial release with the Inkling 2 mixed precision training experiment.
- `inkling2_decode` benchmarks a resident Inkling 2 token step on one device, compares its logits with a
  full-sequence evaluation and optionally checks a cuTile KV update against the ordinary implementation.
- `inkling2_decode --compare-projections` compares direct cuTile reads of selected expert weights and a
  prepared vocabulary projection with the ordinary step. It checks the entire cache and times cancellation.
  Use `--compare-gate-up` to isolate the single-row gate and up projection or `--compare-down` to also
  measure direct grouped down. Both require bitwise agreement with the ordinary step on logits, prefix
  and returned state.
- Checkpoints of the Inkling 2 training state through the training checkpointer of `ryft-checkpoints`
  (`Inkling2Trainer::save` and `Inkling2Trainer::load`), with leaves that move directly between the device and
  storage, and checkpointing and resuming options in the `inkling2_training` binary.

### Changed

- `inkling2_decode` requests full F32 products for F32 runs and both sides of cuTile append comparisons.
  Other BF16 runs keep the backend default. Use `--f32-dot-precision` to override the reported setting.
  The append timing comparison now rejects any differing logit bits.
