#![doc(
    html_logo_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-experiments.svg",
    html_favicon_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-experiments.svg"
)]

//! End-to-end experiments that combine the models of `ryft-models` and the optimizers of `ryft-optimizers` with the
//! XLA backend of `ryft-xla`.
//!
//! Every experiment is a module of this library together with a binary that runs it from the command line. The
//! library part holds the pieces that tests and other experiments reuse (e.g., a compiled training step), and the
//! binary handles arguments and reporting.
//!
//!   - [`inkling_2`] trains the Inkling 2 text decoder. Its [`Inkling2Trainer`](inkling_2::Inkling2Trainer) compiles
//!     the loss, gradients and optimizer update into one device step with floating-point or mixed precision expert
//!     projections. It saves and restores training state through a [`Checkpointer`](ryft_checkpoints::Checkpointer).
//!     The `inkling_2_training` binary times steps on a selected platform and can checkpoint and resume the run.
//!     The `inkling_2_checkpoint` binary writes synthetic checkpoints in the release layout.
//!   - The `inkling_2_decode` binary measures one resident token step. With the `cutile` feature, the module of the
//!     same name supplies CUDA kernels for updating the key and value caches and projecting selected experts directly
//!     from their stacked weights.

// TODO(eaplatanios): Review this module.

pub mod inkling_2;
#[cfg(feature = "cutile")]
pub mod inkling_2_decode;
