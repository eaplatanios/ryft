# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/)
and this project adheres to [Semantic Versioning](https://semver.org/).

<!-- next-header -->
## [Unreleased] - Release Date

### Added

- Added `inkling_2_training --backward-precision` for block-scaled experts. Choose stochastic `mxfp8` (the default) or
  deterministic `bf16` contractions of the saved quantized inputs.
- Added `inkling_2_decode --greedy-steps` for serial validation of device feedback, changing active rows and
  cancellation. Use `--prompt` with the release tokenizer or `--refresh-output` to change projection weights.
- Initial release with the Inkling 2 mixed precision training experiment.
- `inkling_2_decode` benchmarks a resident Inkling 2 token step on one device, compares its logits with a
  full-sequence evaluation and optionally checks a cuTile KV update against the ordinary implementation.
- `inkling_2_decode --compare-projections` compares direct cuTile reads of selected expert weights and a
  prepared vocabulary projection with the ordinary step. It checks the entire cache and times cancellation.
  Use `--compare-gate-up` to isolate the single-row gate and up projection or `--compare-down` to also
  measure direct grouped down. Both require bitwise agreement with the ordinary step on logits, prefix
  and returned state.
- `Inkling2Trainer::save` and `Inkling2Trainer::load` use `ryft_checkpoints::Checkpointer` to transfer training state
  between the device and storage one parameter at a time. The `inkling_2_training` binary can checkpoint and resume a
  run.

### Changed

- `Inkling2ExpertPrecision::BlockScaled` now takes a `BlockScaledBackwardPrecision`. Pass
  `BlockScaledBackwardPrecision::Mxfp8` to reproduce the previous behavior.
- Use `inkling_2` and `inkling_2_decode` for the experiment modules, `inkling_2_training`, `inkling_2_checkpoint`
  and `inkling_2_decode` for the binaries, and `inkling_2_replay` for the replay test. Comparison flags in the
  environment now start with `RYFT_INKLING_2_COMPARE_`.
- `inkling_2_decode` requests full F32 products for F32 runs and both sides of cuTile append comparisons.
  Other BF16 runs keep the backend default. Use `--f32-dot-precision` to override the reported setting.
  The append timing comparison now rejects any differing logit bits.

### Fixed

- The Inkling 2 trainer splits its per-step ThreeFry key through `RandomState`, preserving the checkpointed stream.
- `inkling_2_decode` now matches the observed B200 reduction order for Mini gate and up and reduced down.
  `DirectExpertProjector::for_device` also preserves the reduced decoder's `F32` gate and up sums for the
  activation on B200 and DGX Spark. Standalone results remain `BF16`.
