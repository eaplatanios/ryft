//! Mistral 5 decoders, whose blocks interleave Gated DeltaProduct recurrences with sparse attention over keys selected
//! by a lightning indexer, followed by dense or latent expert feed-forward branches. Every block reads from and writes
//! to several residual streams.
//!
//! Use [`Mistral5Configuration::nano`] or [`Mistral5Configuration::from_json`] for a release and
//! [`Mistral5Configuration::reduced`] for tests. [`Mistral5Importer`] reads a release checkpoint, including its packed
//! `MXFP4` experts, into `F32` master parameters. The vision encoder and the multi-token prediction layers of a release
//! are not supported.
//!
//! The release computes its indexer and its key and value cache in `FP8` and quantizes the inputs of its attention,
//! dense feed-forward and shared expert projections to `MXFP8`. This implementation computes all of them in the compute
//! type instead, so near ties the indexer can select different keys than the release. Several intermediate results
//! (the residual reads, the DeltaProduct reads and gate, the dense pre-activation and the sum of the routed and shared
//! experts) are also rounded at different points than in the release. The indexer breaks exact ties toward earlier
//! positions, which the release leaves unspecified. Freezing the indexer and the router biases during fine-tuning is a
//! choice of this crate, because the release's rules for updating them are not available.
//!
//! ```
//! use ryft_core::Array;
//! use ryft_models::{DecoderInputs, Mistral5Cache, Mistral5Configuration, Mistral5Decoder};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let configuration = Mistral5Configuration::reduced();
//! let weights = Mistral5Decoder::random(&configuration, 7)?;
//! let model = configuration.bind(&weights)?;
//! let inputs = DecoderInputs::new(
//!     Array::matrix(1, 3, vec![2i32, 7, 5])?,
//!     Array::matrix(1, 3, vec![0i32, 1, 2])?,
//!     Array::matrix(1, 3, vec![0i32, 0, 0])?,
//!     Array::matrix(1, 3, vec![true, true, true])?,
//! );
//! let cache = Mistral5Cache::zeros(&configuration, 1, 8)?;
//! let (states, next) = model.extend(&inputs, &cache, &Array::vector(vec![2i32])?)?;
//! let logits = model.project(&states)?;
//! assert_eq!(logits.elements::<f32>()?.len(), configuration.vocabulary_size());
//! assert_eq!(next.lengths().elements::<i32>()?, vec![3]);
//! # Ok(())
//! # }
//! ```

mod attention;
pub mod cache;
pub mod configuration;
pub mod decoder;
mod delta_product;
pub mod experts;
pub mod feed_forward;
pub mod importer;
mod loops;

pub use attention::{Mistral5Indexer, Mistral5SparseAttention};
pub use cache::Mistral5Cache;
pub use configuration::Mistral5Configuration;
pub use decoder::{Mistral5Decoder, Mistral5Model, Mistral5Operations};
pub use delta_product::Mistral5DeltaProduct;
pub use importer::{Mistral5Importer, export_mistral_5_decoder, export_mistral_5_decoder_slices};

#[cfg(test)]
mod tests {
    /// Returns `weights · input` for a row-major matrix `weights` of shape `[outputs, input.len()]`.
    pub(super) fn matrix_vector(weights: &[f32], input: &[f32]) -> Vec<f32> {
        weights
            .chunks(input.len())
            .map(|row| row.iter().zip(input).map(|(weight, value)| weight * value).sum())
            .collect()
    }

    /// Returns the logistic sigmoid `1 / (1 + exp(−value))`.
    pub(super) fn sigmoid(value: f32) -> f32 {
        1.0 / (1.0 + (-value).exp())
    }

    /// Returns `relu(16 · tanh(x / 16))²`, the clamped squared activation of the feed-forward networks and experts, in
    /// plain scalar arithmetic.
    pub(super) fn activation(value: f32) -> f32 {
        (16.0 * (value / 16.0).tanh()).max(0.0).powi(2)
    }
}
