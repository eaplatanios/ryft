//! Configuration of the Inkling 2 text decoder.

use std::collections::HashMap;

use ryft_core::DataType;
use ryft_sequences::InklingTemplate;
use serde::Deserialize;

use crate::attention::DEFAULT_ATTENTION_SCORE_BUDGET;
use crate::errors::validate_compute_type;
use crate::{BlockScaledFormat, ConfigurationError};

// TODO(eaplatanios): Review this module.

/// Configuration of the fixed loop of an Inkling 2 decoder, which applies a contiguous range of core layers several
/// times with shared weights.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Inkling2LoopConfiguration {
    /// Index of the first core layer.
    core_start: usize,

    /// Index after the last core layer.
    core_end: usize,

    /// Number of times that the core layers are applied.
    pass_count: usize,

    /// Rank of the low rank gates that merge the messages of the previous pass into the inputs of a core layer.
    gate_rank: usize,
}

impl Inkling2LoopConfiguration {
    /// Creates a new [`Inkling2LoopConfiguration`].
    #[inline]
    fn new(core_start: usize, core_end: usize, pass_count: usize, gate_rank: usize) -> Self {
        Self { core_start, core_end, pass_count, gate_rank }
    }

    /// Returns the index of the first core layer.
    #[inline]
    pub fn core_start(&self) -> usize {
        self.core_start
    }

    /// Returns the index after the last core layer.
    #[inline]
    pub fn core_end(&self) -> usize {
        self.core_end
    }

    /// Returns the number of times that the core layers are applied.
    #[inline]
    pub fn pass_count(&self) -> usize {
        self.pass_count
    }

    /// Returns the rank of the low rank gates that merge the messages of the previous pass into a core layer.
    #[inline]
    pub fn gate_rank(&self) -> usize {
        self.gate_rank
    }
}

/// Shapes and numerical constants for an Inkling 2 decoder. Choose [`Self::mini`] or [`Self::small`] for released
/// weights and [`Self::reduced`] for a small model with Mini's layer layout. The training and inference representations
/// of the same decoder share this configuration. Every constructor and builder checks its result, so a configuration
/// always describes a decoder that this implementation supports.
#[derive(Clone, Debug, PartialEq)]
pub struct Inkling2Configuration {
    /// Maximum number of positions in one document.
    maximum_sequence_length: usize,

    /// Width of the residual stream.
    hidden_size: usize,

    /// Number of physical layers (i.e., distinct sets of layer weights).
    layer_count: usize,

    /// Number of rows of the embedding and unembedding matrices, including padding rows that never receive
    /// probability.
    vocabulary_size: usize,

    /// Number of leading vocabulary entries that the loss and the sampling distribution are normalized over.
    usable_vocabulary_size: usize,

    /// Number of query heads of every attention layer.
    head_count: usize,

    /// Number of key and value heads of every attention layer, which must divide [`Self::head_count`].
    key_value_head_count: usize,

    /// Width of every attention head.
    head_size: usize,

    /// Number of components of the query conditioned relative position features of every query head.
    relative_size: usize,

    /// Number of backward distances (starting at zero) that have a learned relative position table entry.
    relative_extent: usize,

    /// Number of positions (including the query position itself) that a local attention layer attends over.
    local_window_size: usize,

    /// Indices of the layers that use local attention. The remaining layers use global attention.
    local_layers: Vec<usize>,

    /// Position scale floor of the logarithmic scaling of global attention queries.
    log_scaling_floor: f64,

    /// Slope of the logarithmic scaling of global attention queries.
    log_scaling_alpha: f64,

    /// Stabilizer of every root mean square normalization.
    normalization_epsilon: f64,

    /// Largest L2 length of a query or key head vector.
    query_key_clip_threshold: f64,

    /// Largest L2 length of the relative position features of a query head.
    relative_clip_threshold: f64,

    /// Number of taps of every causal short convolution.
    convolution_width: usize,

    /// Soft cap of the output logits.
    logit_softcap: f64,

    /// Number of physical layers per attention residual block.
    block_layer_count: usize,

    /// Number of routed experts of every layer.
    expert_count: usize,

    /// Number of experts that every token is routed to.
    experts_per_token: usize,

    /// Width of the hidden activation of every expert.
    expert_size: usize,

    /// Soft cap of the gate branch of the expert activation.
    gate_softcap: f64,

    /// Soft cap of the up branch of the expert activation.
    up_softcap: f64,

    /// Sum of the routing weights of the experts selected for a token.
    route_scale: f64,

    /// Loop over the core layers, or [`None`] for a decoder that applies every layer once.
    r#loop: Option<Inkling2LoopConfiguration>,

    /// Number of leading layers whose expert projections are stored and trained in `NVFP4`. The remaining layers use
    /// `MXFP8`.
    nvfp4_layer_count: usize,

    /// Data type at which the decoder computes its projections and stores the residual stream between layers.
    /// Normalizations, residual reads, attention reductions, routing, and the loss always compute in `F32`.
    compute_type: DataType,

    /// Maximum bytes for one direct attention score matrix.
    attention_score_budget: usize,
}

impl Inkling2Configuration {
    /// Returns the configuration of the Inkling 2 Mini release (i.e., the `text_config` of the `config.json` at
    /// revision `ed40e7da625f594fc9c4990f5f66be24873c22d7` of `thinkingmachines/Inkling-2-Mini`), computing at `BF16`.
    pub fn mini() -> Self {
        Self {
            maximum_sequence_length: InklingTemplate::V2.maximum_sequence_length(),
            hidden_size: 2304,
            layer_count: 24,
            vocabulary_size: 201_024,
            usable_vocabulary_size: 200_058,
            head_count: 24,
            key_value_head_count: 8,
            head_size: 128,
            relative_size: 16,
            relative_extent: 1024,
            local_window_size: 1024,
            local_layers: (0..24).filter(|layer| layer % 6 != 5).collect(),
            log_scaling_floor: 8192.0,
            log_scaling_alpha: 0.1,
            normalization_epsilon: 1e-6,
            query_key_clip_threshold: 512f64.sqrt(),
            relative_clip_threshold: 8.0,
            convolution_width: 4,
            logit_softcap: 30.0,
            block_layer_count: 6,
            expert_count: 128,
            experts_per_token: 8,
            expert_size: 1152,
            gate_softcap: 4.0,
            up_softcap: 25.0,
            route_scale: 8.0,
            r#loop: Some(Inkling2LoopConfiguration::new(6, 18, 3, 64)),
            nvfp4_layer_count: 20,
            compute_type: DataType::BF16,
            attention_score_budget: DEFAULT_ATTENTION_SCORE_BUDGET,
        }
    }

    /// Returns the configuration of Inkling 2 Small from [the release](super::inkling_2_small_manifest). Small has
    /// 48 distinct layers and no loop. Its first 40 layers store expert projections in `NVFP4` and the rest in `MXFP8`.
    pub fn small() -> Self {
        Self {
            hidden_size: 4608,
            layer_count: 48,
            head_count: 48,
            local_layers: (0..48).filter(|layer| layer % 6 != 5).collect(),
            expert_count: 384,
            expert_size: 2304,
            r#loop: None,
            nvfp4_layer_count: 40,
            ..Self::mini()
        }
    }

    /// Returns a reduced configuration with the layer layout of the release and small widths. It keeps 24 physical
    /// layers in blocks of six with the last layer of every block global, the three pass loop over layers `6..18` with
    /// all four loop gates, grouped query attention with three query heads per key and value head, relative position
    /// features, routing to 8 experts, and 20 `NVFP4` layers followed by 4 `MXFP8` layers. The hidden size and the
    /// expert size are multiples of 32, so both block-scaled formats apply to every expert projection. The local window
    /// and the relative extent are small, so short sequences cross the window and extent boundaries.
    pub fn reduced() -> Self {
        Self {
            hidden_size: 128,
            vocabulary_size: 512,
            usable_vocabulary_size: 500,
            head_count: 6,
            key_value_head_count: 2,
            head_size: 32,
            relative_size: 8,
            relative_extent: 12,
            local_window_size: 8,
            expert_count: 16,
            expert_size: 64,
            r#loop: Some(Inkling2LoopConfiguration::new(6, 18, 3, 16)),
            ..Self::mini()
        }
    }

    /// Parses the decoder settings in `config.json`. Models with Mini or Small expert layouts default to the
    /// corresponding release's precision split. The alternate Small release uses `MXFP8` throughout. Other layouts
    /// default to `NVFP4` for every projection. Supply the [precision manifest](Self::with_quantization_manifest)
    /// to read the exact split.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigurationError::InvalidJson`] for malformed or missing fields and [`ConfigurationError::Invalid`]
    /// for unsupported options or inconsistent dimensions.
    pub fn from_json(json: &str) -> Result<Self, ConfigurationError> {
        let release: Release = serde_json::from_str(json)
            .map_err(|error| ConfigurationError::InvalidJson { message: error.to_string() })?;
        let text = release.text_config;
        let (model, decoder) = if text.loop_config.is_some() {
            ("inkling2_loop", "inkling2_loop_text")
        } else {
            ("inkling2", "inkling2_text")
        };
        if release.model_type.is_some_and(|name| name != model) || text.model_type.is_some_and(|name| name != decoder) {
            return Err(ConfigurationError::Invalid {
                message: format!("expected `model_type` values `{model}` and `{decoder}` for this layer schedule"),
            });
        }

        if text.swa_num_attention_heads != text.num_attention_heads
            || text.swa_num_key_value_heads != text.num_key_value_heads
            || text.swa_head_dim != text.head_dim
        {
            return Err(ConfigurationError::Invalid {
                message: "local and global attention require the same head counts and head size".to_string(),
            });
        }
        if text.n_shared_experts != 0 {
            return Err(ConfigurationError::Invalid { message: "`n_shared_experts` must be 0".to_string() });
        }
        for (name, actual, expected) in [
            ("attn_res_normalize_values", text.attn_res_normalize_values, true),
            ("use_value_norm_no_gamma", text.use_value_norm_no_gamma, true),
            ("use_gate_bias", text.use_gate_bias, true),
            ("q_bias", text.q_bias, false),
            ("o_bias", text.o_bias, false),
            ("pre_norm_pre_affine", text.pre_norm_pre_affine, false),
            ("final_norm_pre_affine", text.final_norm_pre_affine, false),
        ] {
            if actual != expected {
                return Err(ConfigurationError::Invalid { message: format!("`{name}` must be {expected}") });
            }
        }

        let r#loop = match text.loop_config {
            Some(settings) if settings.is_varloop => {
                return Err(ConfigurationError::Invalid {
                    message: "variable loop checkpoints are not supported".to_string(),
                });
            }
            Some(settings) => Some(Inkling2LoopConfiguration::new(
                settings.core_start,
                settings.core_end,
                settings.num_passes,
                settings.gate_rank,
            )),
            None => None,
        };

        let mut configuration = Self {
            maximum_sequence_length: text.model_max_length.unwrap_or(InklingTemplate::V2.maximum_sequence_length()),
            hidden_size: text.hidden_size,
            layer_count: text.num_hidden_layers,
            vocabulary_size: text.vocab_size,
            usable_vocabulary_size: text.unpadded_vocab_size,
            head_count: text.num_attention_heads,
            key_value_head_count: text.num_key_value_heads,
            head_size: text.head_dim,
            relative_size: text.d_rel,
            relative_extent: text.rel_extent,
            local_window_size: text.sliding_window_size,
            local_layers: text.local_layer_ids,
            log_scaling_floor: text.log_scaling_n_floor,
            log_scaling_alpha: text.log_scaling_alpha,
            normalization_epsilon: text.rms_norm_eps,
            query_key_clip_threshold: text.qk_l2_clip_threshold,
            relative_clip_threshold: text.rel_l2_clip_threshold,
            convolution_width: text.sconv_kernel_size,
            logit_softcap: text.final_logit_softcapping,
            block_layer_count: text.n_layers_per_attn_res_block,
            expert_count: text.n_routed_experts,
            experts_per_token: text.num_experts_per_tok,
            expert_size: text.intermediate_size,
            gate_softcap: text.mlp_gate_softcap,
            up_softcap: text.mlp_up_softcap,
            route_scale: text.route_scale,
            r#loop,
            nvfp4_layer_count: text.num_hidden_layers,
            compute_type: DataType::BF16,
            attention_score_budget: DEFAULT_ATTENTION_SCORE_BUDGET,
        };
        configuration.local_layers.sort_unstable();
        configuration.validate()?;

        match release.quantization_config {
            Some(Quantization::Fp8 { activation_scheme, weight_block_size: [1, 32], scale_fmt })
                if activation_scheme == "dynamic" && scale_fmt == "ue8m0" =>
            {
                configuration.nvfp4_layer_count = 0;
                return Ok(configuration);
            }
            Some(Quantization::ModelOpt { quant_algo }) if quant_algo == "NVFP4" => {}
            None => {}
            _ => {
                return Err(ConfigurationError::Invalid {
                    message: "unsupported `quantization_config` in the Inkling 2 release".to_string(),
                });
            }
        }

        // Both mixed releases carry the top-level label `NVFP4`. Match the physical expert stacks so changing
        // the context length or an attention setting cannot change the inferred precision.
        for preset in [Self::mini(), Self::small()] {
            if configuration.layer_count == preset.layer_count
                && configuration.hidden_size == preset.hidden_size
                && configuration.expert_count == preset.expert_count
                && configuration.expert_size == preset.expert_size
            {
                configuration.nvfp4_layer_count = preset.nvfp4_layer_count;
                break;
            }
        }
        Ok(configuration)
    }

    /// Reads the expert precision split from `hf_quant_config.json`. Each physical layer must name both projections,
    /// including the layers visited more than once. Checks their weight and activation recipes against the supported
    /// [`BlockScaledFormat`]s. The checkpoint importer verifies the corresponding stored arrays.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigurationError`] for an invalid manifest, unsupported format, incomplete coverage or a split that
    /// cannot be represented by a prefix of `NVFP4` layers followed by `MXFP8` layers.
    pub fn with_quantization_manifest(mut self, json: &str) -> Result<Self, ConfigurationError> {
        let manifest: QuantizationManifest = serde_json::from_str(json)
            .map_err(|error| ConfigurationError::InvalidJson { message: error.to_string() })?;
        if manifest.quant_method != "inkling2" {
            return Err(ConfigurationError::Invalid {
                message: "expected the `inkling2` quantization method".to_string(),
            });
        }

        let mut projections = HashMap::new();
        for group in &manifest.model.parameter_groups {
            let format = match (
                group.weight_transform.as_str(),
                group.weight_block_shape.as_slice(),
                &group.required_activation_quantization,
            ) {
                ("cast", [], None) if !group.tensors.iter().any(|name| name.contains(".mlp.experts.")) => continue,
                ("nvfp4_nearest", [1, 16], Some(activation))
                    if group.compute_dtype.as_deref().is_none_or(|value| value == "nvfp4")
                        && group.output_dtype.as_deref().is_none_or(|value| value == "uint8")
                        && group.weight_scale_format.as_deref() == Some("amax_denominator")
                        && activation.matches(BlockScaledFormat::Nvfp4) =>
                {
                    BlockScaledFormat::Nvfp4
                }
                ("mxfp8_nearest", [32, 32], Some(activation))
                    if group.compute_dtype.as_deref().is_none_or(|value| value == "mxfp8")
                        && group.output_dtype.as_deref().is_none_or(|value| value == "float8_e4m3fn")
                        && group.weight_scale_format.is_none()
                        && activation.matches(BlockScaledFormat::Mxfp8) =>
                {
                    BlockScaledFormat::Mxfp8
                }
                _ => {
                    return Err(ConfigurationError::Invalid {
                        message: format!(
                            "unsupported weight or activation quantization for `{}`",
                            group.weight_transform
                        ),
                    });
                }
            };
            for name in &group.tensors {
                if projections.insert(name, format).is_some() {
                    return Err(ConfigurationError::Invalid {
                        message: format!("repeated projection `{name}` in the quantization manifest"),
                    });
                }
            }
        }

        self.nvfp4_layer_count = 0;
        for layer in 0..self.layer_count {
            let prefix = format!("model.llm.layers.{layer}.mlp.experts");
            let gate_up = projections.remove(&format!("{prefix}.w13_weight"));
            let down = projections.remove(&format!("{prefix}.w2_weight"));
            match (gate_up, down) {
                (Some(BlockScaledFormat::Nvfp4), Some(BlockScaledFormat::Nvfp4)) if self.nvfp4_layer_count == layer => {
                    self.nvfp4_layer_count += 1;
                }
                (Some(BlockScaledFormat::Mxfp8), Some(BlockScaledFormat::Mxfp8)) => {}
                _ => {
                    return Err(ConfigurationError::Invalid {
                        message: format!("missing or inconsistent expert quantization for layer {layer}"),
                    });
                }
            }
        }
        if !projections.is_empty() {
            return Err(ConfigurationError::Invalid {
                message: "quantization manifest contains unexpected packed projections".to_string(),
            });
        }

        Ok(self)
    }

    /// Returns this configuration with the provided number of leading layers whose expert projections use `NVFP4`.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigurationError::Invalid`] for a count that exceeds [`Self::layer_count`].
    pub fn with_nvfp4_layer_count(mut self, nvfp4_layer_count: usize) -> Result<Self, ConfigurationError> {
        if nvfp4_layer_count > self.layer_count {
            return Err(ConfigurationError::Invalid {
                message: format!("NVFP4 layer count {nvfp4_layer_count} exceeds layer count {}", self.layer_count),
            });
        }

        self.nvfp4_layer_count = nvfp4_layer_count;
        Ok(self)
    }

    /// Returns this configuration with the provided compute data type (refer to [`Self::compute_type`]).
    ///
    /// # Errors
    ///
    /// Returns [`ConfigurationError::Invalid`] for types other than `F32` and `BF16`.
    pub fn with_compute_type(mut self, compute_type: DataType) -> Result<Self, ConfigurationError> {
        validate_compute_type(compute_type)?;
        self.compute_type = compute_type;
        Ok(self)
    }

    /// Returns this configuration with the provided byte budget for direct attention scores (refer to
    /// [`Self::attention_score_budget`]). Set it to zero to tile every eligible read longer than 1,024 keys.
    pub fn with_attention_score_budget(mut self, bytes: usize) -> Self {
        self.attention_score_budget = bytes;
        self
    }

    /// Returns the maximum number of positions in one document.
    #[inline]
    pub fn maximum_sequence_length(&self) -> usize {
        self.maximum_sequence_length
    }

    /// Returns the width of the residual stream.
    #[inline]
    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    /// Returns the number of physical layers (i.e., distinct sets of layer weights).
    #[inline]
    pub fn layer_count(&self) -> usize {
        self.layer_count
    }

    /// Returns the number of rows of the embedding and unembedding matrices, including padding rows.
    #[inline]
    pub fn vocabulary_size(&self) -> usize {
        self.vocabulary_size
    }

    /// Returns the number of leading vocabulary entries that the loss and the sampling distribution are normalized
    /// over. The remaining rows of the unembedding matrix are padding and never receive probability.
    #[inline]
    pub fn usable_vocabulary_size(&self) -> usize {
        self.usable_vocabulary_size
    }

    /// Returns the number of query heads of every attention layer.
    #[inline]
    pub fn head_count(&self) -> usize {
        self.head_count
    }

    /// Returns the number of key and value heads of every attention layer.
    #[inline]
    pub fn key_value_head_count(&self) -> usize {
        self.key_value_head_count
    }

    /// Returns the width of every attention head.
    #[inline]
    pub fn head_size(&self) -> usize {
        self.head_size
    }

    /// Returns the number of components of the query conditioned relative position features of every query head.
    #[inline]
    pub fn relative_size(&self) -> usize {
        self.relative_size
    }

    /// Returns the number of backward distances (starting at zero) that have a learned relative position table entry.
    /// Keys at larger distances still take part in global attention, with a zero relative position term.
    #[inline]
    pub fn relative_extent(&self) -> usize {
        self.relative_extent
    }

    /// Returns the number of positions, including the query position itself, that a local attention layer attends
    /// over.
    #[inline]
    pub fn local_window_size(&self) -> usize {
        self.local_window_size
    }

    /// Returns whether `layer` uses local attention.
    #[inline]
    pub fn is_local_layer(&self, layer: usize) -> bool {
        self.local_layers.contains(&layer)
    }

    /// Returns the position scale floor `n` of the logarithmic scaling `1 + alpha · ln(max(1, (position + 1) / n))` of
    /// global attention queries.
    #[inline]
    pub fn log_scaling_floor(&self) -> f64 {
        self.log_scaling_floor
    }

    /// Returns the slope `alpha` of the logarithmic scaling of global attention queries.
    #[inline]
    pub fn log_scaling_alpha(&self) -> f64 {
        self.log_scaling_alpha
    }

    /// Returns the stabilizer of every root mean square normalization.
    #[inline]
    pub fn normalization_epsilon(&self) -> f64 {
        self.normalization_epsilon
    }

    /// Returns the largest L2 length of a query or key head vector.
    #[inline]
    pub fn query_key_clip_threshold(&self) -> f64 {
        self.query_key_clip_threshold
    }

    /// Returns the largest L2 length of the relative position features of a query head.
    #[inline]
    pub fn relative_clip_threshold(&self) -> f64 {
        self.relative_clip_threshold
    }

    /// Returns the number of taps of every causal short convolution.
    #[inline]
    pub fn convolution_width(&self) -> usize {
        self.convolution_width
    }

    /// Returns the soft cap `c` of the output logits, which are computed as `c · tanh(logit / c)`.
    #[inline]
    pub fn logit_softcap(&self) -> f64 {
        self.logit_softcap
    }

    /// Returns the number of physical layers per attention residual block.
    #[inline]
    pub fn block_layer_count(&self) -> usize {
        self.block_layer_count
    }

    /// Returns the number of routed experts of every layer.
    #[inline]
    pub fn expert_count(&self) -> usize {
        self.expert_count
    }

    /// Returns the number of experts that every token is routed to.
    #[inline]
    pub fn experts_per_token(&self) -> usize {
        self.experts_per_token
    }

    /// Returns the width of the hidden activation of every expert.
    #[inline]
    pub fn expert_size(&self) -> usize {
        self.expert_size
    }

    /// Returns the soft cap of the gate branch of the expert activation.
    #[inline]
    pub fn gate_softcap(&self) -> f64 {
        self.gate_softcap
    }

    /// Returns the soft cap of the up branch of the expert activation.
    #[inline]
    pub fn up_softcap(&self) -> f64 {
        self.up_softcap
    }

    /// Returns the sum of the routing weights of the experts selected for a token.
    #[inline]
    pub fn route_scale(&self) -> f64 {
        self.route_scale
    }

    /// Returns the loop over the core layers, or [`None`] for a decoder that applies every layer once.
    #[inline]
    pub fn r#loop(&self) -> Option<Inkling2LoopConfiguration> {
        self.r#loop
    }

    /// Returns the number of leading layers whose expert projections are stored and trained in `NVFP4`. The remaining
    /// layers use `MXFP8`. A [quantized importer](crate::Inkling2Importer::with_quantized) checks the checkpoint
    /// against this split. Pass the same count to [`BlockScaledExpertProjector`](crate::BlockScaledExpertProjector)
    /// when training from master weights.
    #[inline]
    pub fn nvfp4_layer_count(&self) -> usize {
        self.nvfp4_layer_count
    }

    /// Returns the data type at which the decoder computes its projections and stores the residual stream between
    /// layers. Normalizations, residual reads, attention reductions, routing, and the loss always compute in `F32`.
    #[inline]
    pub fn compute_type(&self) -> DataType {
        self.compute_type
    }

    /// Returns the byte budget for the `F32` scores of one query block across all batch rows and query heads. The
    /// default is 128 MiB. Local text windows and reads of at most 1,024 keys always use a single softmax. Other
    /// buffers and gradients can require additional memory.
    #[inline]
    pub fn attention_score_budget(&self) -> usize {
        self.attention_score_budget
    }

    /// Returns whether `layer` is one of the core layers of the loop.
    #[inline]
    pub fn is_core_layer(&self, layer: usize) -> bool {
        self.r#loop.is_some_and(|r#loop| (r#loop.core_start..r#loop.core_end).contains(&layer))
    }

    /// Returns the indices of the physical layers in the order in which the decoder applies them, with one entry per
    /// layer application. Core layers appear once per pass.
    pub fn layer_schedule(&self) -> Vec<usize> {
        match self.r#loop {
            None => (0..self.layer_count).collect(),
            Some(r#loop) => (0..r#loop.core_start)
                .chain((0..r#loop.pass_count).flat_map(|_| r#loop.core_start..r#loop.core_end))
                .chain(r#loop.core_end..self.layer_count)
                .collect(),
        }
    }

    /// Checks that a parsed configuration describes a decoder that this implementation supports, returning
    /// [`ConfigurationError::Invalid`] that names the first violated requirement.
    fn validate(&self) -> Result<(), ConfigurationError> {
        for (name, value) in [
            ("maximum sequence length", self.maximum_sequence_length),
            ("hidden size", self.hidden_size),
            ("layer count", self.layer_count),
            ("head count", self.head_count),
            ("key and value head count", self.key_value_head_count),
            ("head size", self.head_size),
            ("relative size", self.relative_size),
            ("relative extent", self.relative_extent),
            ("local window size", self.local_window_size),
            ("convolution width", self.convolution_width),
            ("block layer count", self.block_layer_count),
            ("expert count", self.expert_count),
            ("experts per token", self.experts_per_token),
            ("expert size", self.expert_size),
            ("usable vocabulary size", self.usable_vocabulary_size),
            ("vocabulary size", self.vocabulary_size),
        ] {
            if value == 0 {
                return Err(ConfigurationError::Invalid { message: format!("{name} must be positive") });
            }
            if value > i32::MAX as usize {
                return Err(ConfigurationError::Invalid { message: format!("{name} exceeds `i32::MAX`") });
            }
        }

        for (name, value) in [
            ("log scaling floor", self.log_scaling_floor),
            ("normalization epsilon", self.normalization_epsilon),
            ("query and key clip threshold", self.query_key_clip_threshold),
            ("relative clip threshold", self.relative_clip_threshold),
            ("logit soft cap", self.logit_softcap),
            ("gate soft cap", self.gate_softcap),
            ("up soft cap", self.up_softcap),
            ("route scale", self.route_scale),
        ] {
            if !(value as f32).is_finite() || value as f32 <= 0.0 {
                return Err(ConfigurationError::Invalid {
                    message: format!("{name} must be positive and finite in `f32`"),
                });
            }
        }
        if !(self.log_scaling_alpha as f32).is_finite() || self.log_scaling_alpha < 0.0 {
            return Err(ConfigurationError::Invalid {
                message: "log scaling slope must be non-negative and finite in `f32`".to_string(),
            });
        }

        if self.usable_vocabulary_size > self.vocabulary_size {
            return Err(ConfigurationError::Invalid {
                message: format!(
                    "usable vocabulary size {} exceeds vocabulary size {}",
                    self.usable_vocabulary_size, self.vocabulary_size,
                ),
            });
        }
        if !self.head_count.is_multiple_of(self.key_value_head_count) {
            return Err(ConfigurationError::Invalid {
                message: format!(
                    "head count {} is not a multiple of key and value head count {}",
                    self.head_count, self.key_value_head_count,
                ),
            });
        }
        if self.experts_per_token > self.expert_count {
            return Err(ConfigurationError::Invalid {
                message: format!(
                    "experts per token {} exceeds expert count {}",
                    self.experts_per_token, self.expert_count,
                ),
            });
        }
        if !self.layer_count.is_multiple_of(self.block_layer_count) {
            return Err(ConfigurationError::Invalid {
                message: format!(
                    "layer count {} is not a multiple of block layer count {}",
                    self.layer_count, self.block_layer_count,
                ),
            });
        }
        if let Some(layer) = self.local_layers.iter().find(|&&layer| layer >= self.layer_count) {
            return Err(ConfigurationError::Invalid {
                message: format!("local layer {layer} is not one of the {} layers", self.layer_count),
            });
        }
        if self.local_layers.first() != Some(&0) {
            return Err(ConfigurationError::Invalid {
                message: "the first layer must use local attention".to_string(),
            });
        }
        if self.local_layers.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(ConfigurationError::Invalid { message: "local layer indices must be distinct".to_string() });
        }

        // Check the largest parameter of each shape family before constructing its array type. All master
        // parameters must fit in an addressable host array, even when the importer reads only a slice.
        let hidden = self.hidden_size;
        let heads = self.head_count;
        let width = self.convolution_width;
        let largest = [
            [self.vocabulary_size, hidden, 1, 1],
            [heads, self.head_size, hidden, 1],
            [heads, self.relative_size, hidden, 1],
            [self.relative_size, self.relative_extent, 1, 1],
            [self.key_value_head_count, self.head_size.max(hidden), width, 1],
            [self.expert_count, self.expert_size, hidden, 2],
            [self.layer_count, hidden, 2, 1],
            [self.r#loop.map_or(1, |settings| settings.gate_rank), hidden, 2, 1],
        ];
        if largest.iter().any(|shape| {
            shape
                .iter()
                .try_fold(size_of::<f32>(), |bytes, &extent| bytes.checked_mul(extent))
                .is_none_or(|bytes| bytes > isize::MAX as usize)
        }) {
            return Err(ConfigurationError::Invalid {
                message: "a decoder parameter exceeds the host array size limit".to_string(),
            });
        }

        if let Some(r#loop) = self.r#loop {
            // The loop restarts every pass from the state after the last layer before the core, and it reads the
            // blocks that the previous pass completed, so the core must consist of whole blocks and must be preceded
            // by at least one block.
            if r#loop.core_start >= r#loop.core_end || r#loop.core_end > self.layer_count {
                return Err(ConfigurationError::Invalid {
                    message: format!(
                        "core layers {}..{} are not a non-empty range of the {} layers",
                        r#loop.core_start, r#loop.core_end, self.layer_count,
                    ),
                });
            }
            if r#loop.core_start == 0
                || r#loop.core_start % self.block_layer_count != 0
                || r#loop.core_end % self.block_layer_count != 0
            {
                return Err(ConfigurationError::Invalid {
                    message: format!(
                        "core layers {}..{} must start after the first block and consist of whole blocks of {} layers",
                        r#loop.core_start, r#loop.core_end, self.block_layer_count,
                    ),
                });
            }
            if r#loop.pass_count == 0 || r#loop.gate_rank == 0 {
                return Err(ConfigurationError::Invalid {
                    message: "loop pass count and gate rank must be positive".to_string(),
                });
            }

            let core_layers = r#loop.core_end - r#loop.core_start;
            if (r#loop.pass_count - 1) > (i32::MAX as usize - self.layer_count) / core_layers {
                return Err(ConfigurationError::Invalid {
                    message: "the number of layer visits exceeds `i32::MAX`".to_string(),
                });
            }
        }

        Ok(())
    }
}

/// Relevant entries of an Inkling 2 `config.json`. Modality and generation settings belong to their readers.
#[derive(Deserialize)]
struct Release {
    model_type: Option<String>,
    text_config: TextConfiguration,
    quantization_config: Option<Quantization>,
}

/// The `modelopt` label covers mixed precision. The alternate Small checkpoint uses `fp8` on every layer. Every other
/// method deserializes to `Unsupported`, so that [`Inkling2Configuration::from_json`] reports it as an unsupported
/// option instead of malformed JSON.
#[derive(Deserialize)]
#[serde(tag = "quant_method")]
enum Quantization {
    #[serde(rename = "modelopt")]
    ModelOpt { quant_algo: String },
    #[serde(rename = "fp8")]
    Fp8 { activation_scheme: String, weight_block_size: [usize; 2], scale_fmt: String },
    #[serde(other)]
    Unsupported,
}

/// External names for fields that affect layer construction or arithmetic.
#[derive(Deserialize)]
struct TextConfiguration {
    model_type: Option<String>,
    model_max_length: Option<usize>,
    hidden_size: usize,
    num_hidden_layers: usize,
    vocab_size: usize,
    unpadded_vocab_size: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    d_rel: usize,
    rel_extent: usize,
    sliding_window_size: usize,
    local_layer_ids: Vec<usize>,
    log_scaling_n_floor: f64,
    log_scaling_alpha: f64,
    rms_norm_eps: f64,
    qk_l2_clip_threshold: f64,
    rel_l2_clip_threshold: f64,
    sconv_kernel_size: usize,
    final_logit_softcapping: f64,
    n_layers_per_attn_res_block: usize,
    n_routed_experts: usize,
    num_experts_per_tok: usize,
    intermediate_size: usize,
    mlp_gate_softcap: f64,
    mlp_up_softcap: f64,
    route_scale: f64,
    loop_config: Option<LoopConfiguration>,
    swa_num_attention_heads: usize,
    swa_num_key_value_heads: usize,
    swa_head_dim: usize,
    #[serde(default)]
    n_shared_experts: usize,
    #[serde(default)]
    q_bias: bool,
    #[serde(default)]
    o_bias: bool,
    #[serde(default)]
    pre_norm_pre_affine: bool,
    #[serde(default)]
    final_norm_pre_affine: bool,
    #[serde(default = "enabled")]
    attn_res_normalize_values: bool,
    #[serde(default = "enabled")]
    use_value_norm_no_gamma: bool,
    #[serde(default = "enabled")]
    use_gate_bias: bool,
}

/// Settings of the optional middle loop.
#[derive(Deserialize)]
struct LoopConfiguration {
    core_start: usize,
    core_end: usize,
    num_passes: usize,
    gate_rank: usize,
    #[serde(default)]
    is_varloop: bool,
}

/// Quantization metadata for the target model, independent of the drafter.
#[derive(Deserialize)]
struct QuantizationManifest {
    quant_method: String,
    model: QuantizedModel,
}

/// Groups of tensors using the same quantization recipe.
#[derive(Deserialize)]
struct QuantizedModel {
    parameter_groups: Vec<ParameterGroup>,
}

/// Precision metadata for a group of checkpoint arrays.
#[derive(Deserialize)]
struct ParameterGroup {
    compute_dtype: Option<String>,
    output_dtype: Option<String>,
    weight_transform: String,
    weight_block_shape: Vec<usize>,
    weight_scale_format: Option<String>,
    required_activation_quantization: Option<ActivationQuantization>,
    tensors: Vec<String>,
}

/// Activation recipe used by the block-scaled contraction.
#[derive(Deserialize)]
struct ActivationQuantization {
    format: String,
    block_size: usize,
    rounding: String,
    scale_dtype: String,
    amax_type: Option<String>,
    scale_selection_rule: Option<String>,
}

impl ActivationQuantization {
    /// Returns whether the activation quantizer of `format` implements this recipe.
    fn matches(&self, format: BlockScaledFormat) -> bool {
        let (name, size, scale, amax, rule) = match format {
            BlockScaledFormat::Nvfp4 => ("nvfp4_e2m1", 16, "float8_e4m3fn", Some("per_token"), Some("fouroversix_mae")),
            BlockScaledFormat::Mxfp8 => ("mxfp8_e4m3", 32, "ue8m0", None, None),
        };
        self.rounding == "nearest"
            && self.format == name
            && self.block_size == size
            && self.scale_dtype == scale
            && self.amax_type.as_deref() == amax
            && self.scale_selection_rule.as_deref() == rule
    }
}

/// Supplies the default for enabled architecture options omitted from reduced configurations.
fn enabled() -> bool {
    true
}

#[cfg(test)]
mod tests {
    use std::ops::Range;

    use pretty_assertions::assert_eq;
    use serde_json::json;

    use super::*;

    /// `text_config` of the `config.json` of the Inkling 2 Mini release, with the fields that this implementation
    /// reads.
    const INKLING_2_MINI_CONFIG: &str = r#"{
        "model_type": "inkling2_loop",
        "text_config": {
            "hidden_size": 2304, "num_hidden_layers": 24, "vocab_size": 201024, "num_attention_heads": 24,
            "num_key_value_heads": 8, "head_dim": 128, "d_rel": 16, "rel_extent": 1024, "q_bias": false,
            "o_bias": false, "log_scaling_n_floor": 8192, "log_scaling_alpha": 0.1, "rms_norm_eps": 1e-06,
            "use_value_norm_no_gamma": true, "qk_l2_clip_threshold": 22.627416997969522,
            "rel_l2_clip_threshold": 8.0,
            "local_layer_ids": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
            "sconv_kernel_size": 4, "unpadded_vocab_size": 200058, "final_logit_softcapping": 30.0,
            "swa_head_dim": 128, "swa_num_attention_heads": 24, "swa_num_key_value_heads": 8,
            "sliding_window_size": 1024, "n_layers_per_attn_res_block": 6, "attn_res_normalize_values": true,
            "n_routed_experts": 128, "num_experts_per_tok": 8, "n_shared_experts": 0, "intermediate_size": 1152,
            "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0, "route_scale": 8.0, "use_gate_bias": true,
            "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64, "is_varloop": false}
        }
    }"#;

    #[test]
    fn test_inkling_2_loop_configuration_new() {
        let r#loop = Inkling2LoopConfiguration::new(6, 18, 3, 64);
        assert_eq!(r#loop.core_start(), 6);
        assert_eq!(r#loop.core_end(), 18);
        assert_eq!(r#loop.pass_count(), 3);
        assert_eq!(r#loop.gate_rank(), 64);
    }

    #[test]
    fn test_inkling_2_configuration_mini() {
        let configuration = Inkling2Configuration::mini();
        assert_eq!(configuration.validate(), Ok(()));
        assert_eq!(configuration.hidden_size(), 2304);
        assert_eq!(configuration.layer_count(), 24);
        assert_eq!(configuration.vocabulary_size(), 201_024);
        assert_eq!(configuration.usable_vocabulary_size(), 200_058);
        assert_eq!(configuration.head_count(), 24);
        assert_eq!(configuration.key_value_head_count(), 8);
        assert_eq!(configuration.head_size(), 128);
        assert_eq!(configuration.relative_size(), 16);
        assert_eq!(configuration.relative_extent(), 1024);
        assert_eq!(configuration.local_window_size(), 1024);
        assert_eq!(configuration.log_scaling_floor(), 8192.0);
        assert_eq!(configuration.log_scaling_alpha(), 0.1);
        assert_eq!(configuration.normalization_epsilon(), 1e-6);
        assert_eq!(configuration.query_key_clip_threshold(), 22.627416997969522);
        assert_eq!(configuration.relative_clip_threshold(), 8.0);
        assert_eq!(configuration.convolution_width(), 4);
        assert_eq!(configuration.logit_softcap(), 30.0);
        assert_eq!(configuration.block_layer_count(), 6);
        assert_eq!(configuration.expert_count(), 128);
        assert_eq!(configuration.experts_per_token(), 8);
        assert_eq!(configuration.expert_size(), 1152);
        assert_eq!(configuration.gate_softcap(), 4.0);
        assert_eq!(configuration.up_softcap(), 25.0);
        assert_eq!(configuration.route_scale(), 8.0);
        assert_eq!(configuration.r#loop(), Some(Inkling2LoopConfiguration::new(6, 18, 3, 64)));
        assert_eq!(configuration.nvfp4_layer_count(), 20);
        assert_eq!(configuration.compute_type(), DataType::BF16);
    }

    #[test]
    fn test_inkling_2_configuration_small() {
        let configuration = Inkling2Configuration::small();
        assert_eq!(configuration.validate(), Ok(()));
        assert_eq!(configuration.maximum_sequence_length(), 1_048_576);
        assert_eq!(configuration.hidden_size(), 4608);
        assert_eq!(configuration.layer_schedule(), (0..48).collect::<Vec<_>>());
        assert_eq!(configuration.r#loop(), None);
        assert_eq!(configuration.head_count(), 48);
        assert_eq!(configuration.key_value_head_count(), 8);
        assert_eq!(configuration.expert_count(), 384);
        assert_eq!(configuration.expert_size(), 2304);
        assert_eq!(configuration.nvfp4_layer_count(), 40);
        assert_eq!(
            (0..48).filter(|&layer| !configuration.is_local_layer(layer)).collect::<Vec<_>>(),
            [5, 11, 17, 23, 29, 35, 41, 47],
        );
    }

    #[test]
    fn test_inkling_2_configuration_reduced() {
        let configuration = Inkling2Configuration::reduced();
        assert_eq!(configuration.validate(), Ok(()));
        assert_eq!(configuration.hidden_size(), 128);
        assert_eq!(configuration.layer_count(), 24);
        assert_eq!(configuration.expert_count(), 16);
        assert_eq!(configuration.experts_per_token(), 8);
        assert_eq!(configuration.r#loop(), Some(Inkling2LoopConfiguration::new(6, 18, 3, 16)));
        assert_eq!(configuration.nvfp4_layer_count(), 20);
        assert_eq!(configuration.layer_schedule().len(), 48);
    }

    #[test]
    fn test_inkling_2_configuration_from_json() {
        assert_eq!(Inkling2Configuration::from_json(INKLING_2_MINI_CONFIG), Ok(Inkling2Configuration::mini()));

        let mut alternate = serde_json::from_str::<serde_json::Value>(INKLING_2_MINI_CONFIG).unwrap();
        alternate["text_config"]["model_max_length"] = json!(8192);
        let shorter = Inkling2Configuration::from_json(&alternate.to_string()).unwrap();
        assert_eq!(shorter.maximum_sequence_length(), 8192);
        assert_eq!(shorter.nvfp4_layer_count(), 20);

        // The expert stacks of Small select the precision split of the Small release.
        let mut small = serde_json::from_str::<serde_json::Value>(INKLING_2_MINI_CONFIG).unwrap();
        small["text_config"]["hidden_size"] = json!(4608);
        small["text_config"]["num_hidden_layers"] = json!(48);
        small["text_config"]["n_routed_experts"] = json!(384);
        small["text_config"]["intermediate_size"] = json!(2304);
        assert_eq!(Inkling2Configuration::from_json(&small.to_string()).unwrap().nvfp4_layer_count(), 40);

        alternate["quantization_config"] = json!({
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [1, 32],
            "scale_fmt": "ue8m0",
        });
        assert_eq!(Inkling2Configuration::from_json(&alternate.to_string()), shorter.with_nvfp4_layer_count(0));
    }

    #[test]
    fn test_inkling_2_configuration_from_json_invalid_fields() {
        for json in [
            "[1".to_string(),
            "{}".to_string(),
            INKLING_2_MINI_CONFIG.replace(r#""hidden_size": 2304"#, r#""hidden_size": 2.5"#),
            INKLING_2_MINI_CONFIG.replace(r#""is_varloop": false"#, r#""is_varloop": 1"#),
            INKLING_2_MINI_CONFIG.replace(r#""q_bias": false"#, r#""q_bias": null"#),
            INKLING_2_MINI_CONFIG.replace(r#""n_shared_experts": 0"#, r#""n_shared_experts": "0""#),
        ] {
            assert!(matches!(Inkling2Configuration::from_json(&json), Err(ConfigurationError::InvalidJson { .. })));
        }
    }

    #[test]
    fn test_inkling_2_configuration_from_json_unsupported_options() {
        assert_eq!(
            Inkling2Configuration::from_json(
                &INKLING_2_MINI_CONFIG.replace("\"is_varloop\": false", "\"is_varloop\": true")
            ),
            Err(ConfigurationError::Invalid { message: "variable loop checkpoints are not supported".to_string() }),
        );
        assert_eq!(
            Inkling2Configuration::from_json(
                &INKLING_2_MINI_CONFIG.replace("\"swa_head_dim\": 128", "\"swa_head_dim\": 64")
            ),
            Err(ConfigurationError::Invalid {
                message: "local and global attention require the same head counts and head size".to_string()
            }),
        );
        assert_eq!(
            Inkling2Configuration::from_json(
                &INKLING_2_MINI_CONFIG.replace("\"n_shared_experts\": 0", "\"n_shared_experts\": 1")
            ),
            Err(ConfigurationError::Invalid { message: "`n_shared_experts` must be 0".to_string() }),
        );
        assert_eq!(
            Inkling2Configuration::from_json(&INKLING_2_MINI_CONFIG.replace("\"q_bias\": false", "\"q_bias\": true")),
            Err(ConfigurationError::Invalid { message: "`q_bias` must be false".to_string() }),
        );
        assert_eq!(
            Inkling2Configuration::from_json(
                &INKLING_2_MINI_CONFIG.replace("\"model_type\": \"inkling2_loop\"", "\"model_type\": \"inkling2\"")
            ),
            Err(ConfigurationError::Invalid {
                message:
                    "expected `model_type` values `inkling2_loop` and `inkling2_loop_text` for this layer schedule"
                        .to_string(),
            }),
        );

        // Known quantization methods with other settings and unknown methods are both unsupported options.
        let mut quantized = serde_json::from_str::<serde_json::Value>(INKLING_2_MINI_CONFIG).unwrap();
        quantized["quantization_config"] = json!({"quant_method": "modelopt", "quant_algo": "FP8"});
        assert_eq!(
            Inkling2Configuration::from_json(&quantized.to_string()),
            Err(ConfigurationError::Invalid {
                message: "unsupported `quantization_config` in the Inkling 2 release".to_string(),
            }),
        );
        quantized["quantization_config"] = json!({"quant_method": "awq", "bits": 4});
        assert_eq!(
            Inkling2Configuration::from_json(&quantized.to_string()),
            Err(ConfigurationError::Invalid {
                message: "unsupported `quantization_config` in the Inkling 2 release".to_string(),
            }),
        );
    }

    #[test]
    fn test_inkling_2_configuration_with_quantization_manifest() {
        let configuration = Inkling2Configuration::reduced();
        let tensors = |layers: Range<usize>| {
            let mut tensors = Vec::new();
            for layer in layers {
                tensors.push(format!("model.llm.layers.{layer}.mlp.experts.w13_weight"));
                tensors.push(format!("model.llm.layers.{layer}.mlp.experts.w2_weight"));
            }
            tensors
        };
        let manifest = json!({"quant_method": "inkling2", "model": {"parameter_groups": [{
            "compute_dtype": "nvfp4", "output_dtype": "uint8",
            "weight_transform": "nvfp4_nearest", "weight_block_shape": [1, 16], "tensors": tensors(0..12),
            "weight_scale_format": "amax_denominator", "required_activation_quantization": {
                "format": "nvfp4_e2m1", "block_size": 16, "rounding": "nearest", "scale_dtype": "float8_e4m3fn",
                "amax_type": "per_token", "scale_selection_rule": "fouroversix_mae",
            }
        }, {
            "compute_dtype": "mxfp8", "output_dtype": "float8_e4m3fn",
            "weight_transform": "mxfp8_nearest", "weight_block_shape": [32, 32], "tensors": tensors(12..24),
            "required_activation_quantization": {
                "format": "mxfp8_e4m3", "block_size": 32, "rounding": "nearest", "scale_dtype": "ue8m0",
            }
        }]}});
        assert_eq!(
            configuration.clone().with_quantization_manifest(&manifest.to_string()),
            configuration.clone().with_nvfp4_layer_count(12),
        );

        let mut mistyped = manifest.clone();
        mistyped["model"]["parameter_groups"][0]["compute_dtype"] = json!("float32");
        assert_eq!(
            configuration.clone().with_quantization_manifest(&mistyped.to_string()),
            Err(ConfigurationError::Invalid {
                message: "unsupported weight or activation quantization for `nvfp4_nearest`".to_string(),
            }),
        );
        let mut mistyped = manifest.clone();
        mistyped["model"]["parameter_groups"][1]["output_dtype"] = json!("float32");
        assert_eq!(
            configuration.clone().with_quantization_manifest(&mistyped.to_string()),
            Err(ConfigurationError::Invalid {
                message: "unsupported weight or activation quantization for `mxfp8_nearest`".to_string(),
            }),
        );

        let unsupported = manifest.to_string().replace("fouroversix_mae", "six");
        assert_eq!(
            configuration.clone().with_quantization_manifest(&unsupported),
            Err(ConfigurationError::Invalid {
                message: "unsupported weight or activation quantization for `nvfp4_nearest`".to_string(),
            }),
        );

        let incomplete = manifest.to_string().replace(".23.mlp", ".24.mlp");
        assert_eq!(
            configuration.clone().with_quantization_manifest(&incomplete),
            Err(ConfigurationError::Invalid {
                message: "missing or inconsistent expert quantization for layer 23".to_string(),
            }),
        );

        let mut method = manifest.clone();
        method["quant_method"] = json!("modelopt");
        assert_eq!(
            configuration.clone().with_quantization_manifest(&method.to_string()),
            Err(ConfigurationError::Invalid { message: "expected the `inkling2` quantization method".to_string() }),
        );

        let mut repeated = manifest.clone();
        repeated["model"]["parameter_groups"][1]["tensors"] = json!(tensors(11..24));
        assert_eq!(
            configuration.clone().with_quantization_manifest(&repeated.to_string()),
            Err(ConfigurationError::Invalid {
                message:
                    "repeated projection `model.llm.layers.11.mlp.experts.w13_weight` in the quantization manifest"
                        .to_string(),
            }),
        );

        let mut unexpected = manifest.clone();
        unexpected["model"]["parameter_groups"][1]["tensors"] = json!(tensors(12..25));
        assert_eq!(
            configuration.clone().with_quantization_manifest(&unexpected.to_string()),
            Err(ConfigurationError::Invalid {
                message: "quantization manifest contains unexpected packed projections".to_string(),
            }),
        );

        // The `NVFP4` layers must precede the `MXFP8` layers.
        let mut swapped = manifest.clone();
        swapped["model"]["parameter_groups"][0]["tensors"] = json!(tensors(12..24));
        swapped["model"]["parameter_groups"][1]["tensors"] = json!(tensors(0..12));
        assert_eq!(
            configuration.with_quantization_manifest(&swapped.to_string()),
            Err(ConfigurationError::Invalid {
                message: "missing or inconsistent expert quantization for layer 12".to_string(),
            }),
        );
    }

    #[test]
    fn test_inkling_2_configuration_with_nvfp4_layer_count() {
        let configuration = Inkling2Configuration::reduced();
        assert_eq!(configuration.clone().with_nvfp4_layer_count(3).unwrap().nvfp4_layer_count(), 3);
        assert_eq!(configuration.clone().with_nvfp4_layer_count(24).unwrap().nvfp4_layer_count(), 24);
        assert!(matches!(
            configuration.with_nvfp4_layer_count(25),
            Err(ConfigurationError::Invalid { message }) if message == "NVFP4 layer count 25 exceeds layer count 24",
        ));
    }

    #[test]
    fn test_inkling_2_configuration_with_compute_type() {
        let configuration = Inkling2Configuration::reduced();
        assert_eq!(configuration.clone().with_compute_type(DataType::F32).unwrap().compute_type(), DataType::F32);
        assert!(matches!(
            configuration.with_compute_type(DataType::F64),
            Err(ConfigurationError::Invalid { message })
                if message == "expected `f32` or `bf16` computation but got `f64`",
        ));
    }

    #[test]
    fn test_inkling_2_configuration_with_attention_score_budget() {
        let configuration = Inkling2Configuration::mini();
        assert_eq!(configuration.attention_score_budget(), 128 * 1024 * 1024);
        assert_eq!(configuration.with_attention_score_budget(0).attention_score_budget(), 0);
    }

    #[test]
    fn test_inkling_2_configuration_is_local_layer() {
        // The last layer of every block of six is global.
        let configuration = Inkling2Configuration::mini();
        assert_eq!((0..24).filter(|&layer| !configuration.is_local_layer(layer)).collect::<Vec<_>>(), [5, 11, 17, 23]);
    }

    #[test]
    fn test_inkling_2_configuration_is_core_layer() {
        // The middle two blocks are the core of the loop, and a decoder without a loop has no core layers.
        let configuration = Inkling2Configuration::mini();
        assert_eq!(
            (0..24).filter(|&layer| configuration.is_core_layer(layer)).collect::<Vec<_>>(),
            (6..18).collect::<Vec<_>>(),
        );
        let configuration = Inkling2Configuration::small();
        assert_eq!((0..48).filter(|&layer| configuration.is_core_layer(layer)).count(), 0);
    }

    #[test]
    fn test_inkling_2_configuration_layer_schedule() {
        let schedule = Inkling2Configuration::mini().layer_schedule();
        let expected = (0..6).chain(6..18).chain(6..18).chain(6..18).chain(18..24).collect::<Vec<_>>();
        assert_eq!(schedule, expected);

        let mut configuration = Inkling2Configuration::reduced();
        configuration.r#loop = None;
        assert_eq!(configuration.layer_schedule(), (0..24).collect::<Vec<_>>());
    }

    #[test]
    fn test_inkling_2_configuration_validate() {
        let mut configuration = Inkling2Configuration::reduced();
        configuration.logit_softcap = 0.0;
        assert_eq!(
            configuration.validate(),
            Err(ConfigurationError::Invalid {
                message: "logit soft cap must be positive and finite in `f32`".to_string(),
            }),
        );

        let mut configuration = Inkling2Configuration::reduced();
        configuration.log_scaling_alpha = -0.1;
        assert_eq!(
            configuration.validate(),
            Err(ConfigurationError::Invalid {
                message: "log scaling slope must be non-negative and finite in `f32`".to_string(),
            }),
        );

        let mut configuration = Inkling2Configuration::reduced();
        configuration.hidden_size = i32::MAX as usize;
        configuration.expert_size = i32::MAX as usize;
        assert_eq!(
            configuration.validate(),
            Err(ConfigurationError::Invalid {
                message: "a decoder parameter exceeds the host array size limit".to_string(),
            }),
        );

        let mut configuration = Inkling2Configuration::reduced();
        configuration.local_layers.remove(0);
        assert_eq!(
            configuration.validate(),
            Err(ConfigurationError::Invalid { message: "the first layer must use local attention".to_string() }),
        );

        let mut configuration = Inkling2Configuration::reduced();
        configuration.local_layers.insert(1, 0);
        assert_eq!(
            configuration.validate(),
            Err(ConfigurationError::Invalid { message: "local layer indices must be distinct".to_string() }),
        );

        let mut configuration = Inkling2Configuration::reduced();
        configuration.head_size = 0;
        assert_eq!(
            configuration.validate(),
            Err(ConfigurationError::Invalid { message: "head size must be positive".to_string() }),
        );

        let mut configuration = Inkling2Configuration::reduced();
        configuration.usable_vocabulary_size = 513;
        assert_eq!(
            configuration.validate(),
            Err(ConfigurationError::Invalid {
                message: "usable vocabulary size 513 exceeds vocabulary size 512".to_string(),
            }),
        );

        let mut configuration = Inkling2Configuration::reduced();
        configuration.key_value_head_count = 4;
        assert_eq!(
            configuration.validate(),
            Err(ConfigurationError::Invalid {
                message: "head count 6 is not a multiple of key and value head count 4".to_string(),
            }),
        );

        let mut configuration = Inkling2Configuration::reduced();
        configuration.experts_per_token = 17;
        assert_eq!(
            configuration.validate(),
            Err(ConfigurationError::Invalid { message: "experts per token 17 exceeds expert count 16".to_string() }),
        );

        let mut configuration = Inkling2Configuration::reduced();
        configuration.layer_count = 25;
        assert_eq!(
            configuration.validate(),
            Err(ConfigurationError::Invalid {
                message: "layer count 25 is not a multiple of block layer count 6".to_string(),
            }),
        );

        let mut configuration = Inkling2Configuration::reduced();
        configuration.local_layers.push(24);
        assert_eq!(
            configuration.validate(),
            Err(ConfigurationError::Invalid { message: "local layer 24 is not one of the 24 layers".to_string() }),
        );

        let mut configuration = Inkling2Configuration::reduced();
        configuration.r#loop = Some(Inkling2LoopConfiguration::new(18, 30, 3, 16));
        assert_eq!(
            configuration.validate(),
            Err(ConfigurationError::Invalid {
                message: "core layers 18..30 are not a non-empty range of the 24 layers".to_string(),
            }),
        );
        configuration.r#loop = Some(Inkling2LoopConfiguration::new(0, 12, 3, 16));
        assert_eq!(
            configuration.validate(),
            Err(ConfigurationError::Invalid {
                message: "core layers 0..12 must start after the first block and consist of whole blocks of 6 layers"
                    .to_string(),
            }),
        );
        configuration.r#loop = Some(Inkling2LoopConfiguration::new(6, 18, 0, 16));
        assert_eq!(
            configuration.validate(),
            Err(ConfigurationError::Invalid { message: "loop pass count and gate rank must be positive".to_string() }),
        );
        configuration.r#loop = Some(Inkling2LoopConfiguration::new(6, 18, usize::MAX, 16));
        assert_eq!(
            configuration.validate(),
            Err(ConfigurationError::Invalid { message: "the number of layer visits exceeds `i32::MAX`".to_string() }),
        );
    }
}
