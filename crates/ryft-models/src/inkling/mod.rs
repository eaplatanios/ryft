//! The Inkling 2 model family of Thinking Machines.
//!
//! Mini and Small share a text decoder with attention residuals, hybrid local and global attention and routed
//! experts. Mini applies its middle 12 layers three times. Small has distinct weights for each of its 48 layers.
//!
//!   - [`Inkling2Configuration`] describes both releases and a reduced model with Mini's layer layout.
//!   - [`Inkling2Decoder`] holds the parameters. [Bind](Inkling2Decoder::bind) them to a configuration and an
//!     [`ExpertProjector`](crate::ExpertProjector) to select the precision of an [`Inkling2Model`].
//!   - [`Inkling2Cache`] carries the keys, values and short convolution histories between applications of
//!     [`Inkling2Model::decode_step`]. Each active row advances independently within a fixed capacity.
//!   - [`Inkling2Importer`] can [keep the quantized weights](Inkling2Importer::import_quantized) for inference or
//!     [decode them](ryft_checkpoints::Importer::import) into `f32` master parameters for training.
//!     [`export_inkling_2_decoder`] writes the master parameters under the original array names.
//!
//! [`Inkling2Renderer`](crate::Inkling2Renderer) converts conversations to tokens for either release. The decoder
//! importer leaves vision parameters for [`Inkling2VisionEncoder`]. The speculative [`Inkling2Drafter`] has its
//! own checkpoint.

pub mod configuration;
pub mod decoder;
pub mod drafter;
pub mod importer;
pub mod vision;

pub use configuration::{Inkling2Configuration, Inkling2ConfigurationError, Inkling2LoopConfiguration};
pub use decoder::{Inkling2Cache, Inkling2Decoder, Inkling2Diagnostics, Inkling2Model};
pub use drafter::Inkling2Drafter;
pub use importer::{
    INKLING_2_MINI_ARRAY_COUNT, INKLING_2_MINI_CHECKPOINT_FILE, INKLING_2_SMALL_ARRAY_COUNT,
    INKLING_2_SMALL_MXFP8_ARRAY_COUNT, Inkling2Importer, export_inkling_2_decoder, inkling_2_mini_manifest,
    inkling_2_small_manifest, inkling_2_small_mxfp8_manifest,
};
pub use vision::{Inkling2Image, Inkling2VisionConfiguration, Inkling2VisionEncoder};

// TODO(eaplatanios): Review this module.

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{Array, DataType, Slice};
    use serde_json::json;

    use crate::{DecoderInputs, QuantizedExpertProjector};

    use super::*;

    /// Returns a configuration that is small enough for the reference backend and still has every structural feature of
    /// the release, computing in `f32`. It has 8 layers in blocks of two (a local layer followed by a global one), a
    /// loop that applies layers `2..6` twice, two query heads per key and value head, a local window of 4 positions,
    /// relative position entries for 6 distances, and routing to 2 of 4 experts. The first 6 layers are the `NVFP4`
    /// group.
    pub(super) fn test_configuration() -> Inkling2Configuration {
        test_configuration_with_passes(2)
    }

    /// Returns the same small decoder with a configurable middle loop. One pass omits the loop and its gates,
    /// as in Small. Three passes exercise the complete Mini traversal.
    pub(super) fn test_configuration_with_passes(passes: usize) -> Inkling2Configuration {
        test_configuration_with_schedule(8, passes)
    }

    /// Varies the visit count independently of the hidden width for paired drafter tests.
    pub(super) fn test_configuration_with_schedule(layers: usize, passes: usize) -> Inkling2Configuration {
        let settings =
            (passes != 1).then(|| json!({"core_start": 2, "core_end": 6, "num_passes": passes, "gate_rank": 8}));
        let configuration = json!({"text_config": {
            "hidden_size": 32, "num_hidden_layers": layers, "vocab_size": 64, "unpadded_vocab_size": 60,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "swa_num_attention_heads": 4,
            "swa_num_key_value_heads": 2, "swa_head_dim": 8, "d_rel": 4, "rel_extent": 6, "sliding_window_size": 4,
            "local_layer_ids": [0, 2, 4, 6], "log_scaling_n_floor": 4, "log_scaling_alpha": 0.1,
            "rms_norm_eps": 1e-06, "qk_l2_clip_threshold": 2.5, "rel_l2_clip_threshold": 1.5,
            "sconv_kernel_size": 4, "final_logit_softcapping": 30.0, "n_layers_per_attn_res_block": 2,
            "n_routed_experts": 4, "num_experts_per_tok": 2, "intermediate_size": 32, "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0, "route_scale": 8.0,
            "model_max_length": 256, "loop_config": settings
        }});
        Inkling2Configuration::from_json(&configuration.to_string())
            .unwrap()
            .with_nvfp4_layer_count(6)
            .with_compute_type(DataType::F32)
    }

    /// Returns a decoder with pseudo-random parameters for `configuration`.
    pub(super) fn test_decoder(configuration: &Inkling2Configuration) -> Inkling2Decoder<Array> {
        Inkling2Decoder::random(configuration, 7).unwrap()
    }

    /// Returns inputs for one sequence that consists of the provided documents followed by `padding` padding
    /// positions.
    pub(super) fn test_inputs(documents: &[&[i32]], padding: usize) -> DecoderInputs<Array> {
        let (mut tokens, mut positions, mut segments, mut valid) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (segment, document) in documents.iter().enumerate() {
            for (position, &token) in document.iter().enumerate() {
                tokens.push(token);
                positions.push(position as i32);
                segments.push(segment as i32);
                valid.push(true);
            }
        }

        let length = tokens.len() + padding;
        tokens.resize(length, 0);
        positions.resize(length, 0);
        segments.resize(length, documents.len() as i32);
        valid.resize(length, false);

        DecoderInputs::new(
            Array::matrix(1, length, tokens).unwrap(),
            Array::matrix(1, length, positions).unwrap(),
            Array::matrix(1, length, segments).unwrap(),
            Array::matrix(1, length, valid).unwrap(),
        )
    }

    #[test]
    fn test_inkling_2_model_decode_step_imported_projections() {
        let configuration = test_configuration();
        let checkpoint = importer::tests::test_packed_checkpoint();
        let decoder = Inkling2Importer::new(configuration.clone())
            .import_quantized(&checkpoint, |_, array| Ok(array))
            .unwrap();

        // Cached steps must select the same experts and their corresponding scales as full sequences on every visit,
        // including when the loop revisits a layer.
        let model = decoder.bind(&configuration, QuantizedExpertProjector::new(configuration.compute_type())).unwrap();
        let tokens = [11, 42];
        let logits = model.logits(&test_inputs(&[&tokens], 0)).unwrap();
        let mut cache = Inkling2Cache::zeros(&configuration, 1, tokens.len()).unwrap();
        for (position, token) in tokens.iter().enumerate() {
            let input = test_inputs(&[&[*token]], 0);
            let (actual, next) = model.decode_step(input.tokens(), input.valid(), &cache).unwrap();
            let expected = logits.slice_axis(1, position, position + 1, 1).unwrap();
            assert_eq!(actual, expected);
            cache = next;
        }
    }
}
