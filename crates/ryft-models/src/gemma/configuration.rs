//! Validated text decoder layouts for Gemma 4.
//!
//! Use [`Gemma4Configuration::new`] for pretrained or instruction-tuned weights and [`Gemma4Configuration::reduced`] to
//! exercise the same layer types on small arrays. [`Gemma4Configuration::from_json`] checks a release's explicit layer
//! schedule, projection sizes, normalization, rotary embeddings and weight sharing before any weights are read.

use ryft_core::DataType;
use ryft_sequences::renderers::Gemma4Template;
use serde::Deserialize;

use crate::ConfigurationError;
use crate::attention::DEFAULT_ATTENTION_SCORE_BUDGET;
use crate::cache::KeyValueCacheLayout;
use crate::errors::validate_compute_type;

/// Vocabulary size of the reduced layouts, which also selects the reduced media and assistant dimensions.
const REDUCED_VOCABULARY_SIZE: usize = 32;

/// Architectures of the [Gemma 4 releases](https://huggingface.co/collections/google/gemma-4). Pretrained and
/// instruction-tuned checkpoints of each size use the same decoder layout.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Gemma4Variant {
    /// E2B, with per-layer inputs and double-width feed-forward layers wherever keys and values are reused.
    E2B,

    /// E4B, with per-layer inputs and a constant feed-forward width.
    E4B,

    /// 12B Unified, with direct visual and audio projections.
    Unified12B,

    /// 26B-A4B, with a dense branch and a parallel mixture of experts.
    Moe26BA4B,

    /// 31B, with dense feed-forward layers.
    Dense31B,
}

impl Gemma4Variant {
    /// Returns the maximum context length in tokens.
    #[inline]
    pub fn maximum_sequence_length(self) -> usize {
        Gemma4Template::from(self).maximum_sequence_length()
    }
}

impl From<Gemma4Variant> for Gemma4Template {
    fn from(variant: Gemma4Variant) -> Self {
        match variant {
            Gemma4Variant::E2B => Self::E2B,
            Gemma4Variant::E4B => Self::E4B,
            Gemma4Variant::Unified12B => Self::Unified12B,
            Gemma4Variant::Moe26BA4B => Self::Moe26BA4B,
            Gemma4Variant::Dense31B => Self::Dense31B,
        }
    }
}

/// Dimensions, attention schedule and compute precision of a Gemma 4 text decoder.
///
/// Layer indices are in `0..layer_count`. Local and global attention can have different head widths, numbers of key and
/// value heads and rotary frequencies. In E2B and E4B a suffix of the decoder reuses keys and values from earlier
/// layers. [`Self::shared_layer`] identifies the single producer whose history each such layer reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gemma4Configuration {
    /// Architecture, also of a reduced layout.
    variant: Gemma4Variant,

    /// Data type of projections and cached keys and values.
    compute_type: DataType,

    /// Byte budget for the `F32` scores of one query block.
    attention_score_budget: usize,

    /// Width of the residual stream.
    hidden_size: usize,

    /// Number of rows in the tied embedding and output matrix.
    vocabulary_size: usize,

    /// Number of query heads.
    head_count: usize,

    /// Number of key and value heads of local layers.
    local_key_value_heads: usize,

    /// Number of key and value heads of global layers.
    global_key_value_heads: usize,

    /// Head width of local layers. Global heads are twice as wide.
    local_head_size: usize,

    /// Number of positions in the local attention window, including the current position.
    local_window_size: usize,

    /// Width of the dense feed-forward branch, doubled in the E2B layers that reuse keys and values.
    intermediate_size: usize,

    /// Width of each layer's additional input, or zero if the model has none.
    per_layer_input_size: usize,

    /// Number of routed experts per layer, or zero for dense models.
    expert_count: usize,

    /// Number of experts selected per token, or zero for dense models.
    experts_per_token: usize,

    /// Feed-forward width of each expert, or zero for dense models.
    expert_size: usize,

    /// Attention kind of each layer.
    layers: Vec<AttentionKind>,

    /// Number of leading layers that produce their own keys and values, or zero for an assistant.
    producer_count: usize,
}

impl Gemma4Configuration {
    /// Returns the released layout of `variant` with `BF16` projections.
    pub fn new(variant: Gemma4Variant) -> Self {
        let (layer_count, hidden_size, head_count, local_key_value_heads, global_key_value_heads) = match variant {
            Gemma4Variant::E2B => (35, 1536, 8, 1, 1),
            Gemma4Variant::E4B => (42, 2560, 8, 2, 2),
            Gemma4Variant::Unified12B => (48, 3840, 16, 8, 1),
            Gemma4Variant::Moe26BA4B => (30, 2816, 16, 8, 2),
            Gemma4Variant::Dense31B => (60, 5376, 32, 16, 4),
        };
        let shared_count = match variant {
            Gemma4Variant::E2B => 20,
            Gemma4Variant::E4B => 18,
            Gemma4Variant::Unified12B | Gemma4Variant::Moe26BA4B | Gemma4Variant::Dense31B => 0,
        };
        let period = if variant == Gemma4Variant::E2B { 5 } else { 6 };
        let layers = (1..=layer_count)
            .map(|index| if index % period == 0 { AttentionKind::Global } else { AttentionKind::Local })
            .collect();
        let routed = variant == Gemma4Variant::Moe26BA4B;

        Self {
            variant,
            compute_type: DataType::BF16,
            attention_score_budget: DEFAULT_ATTENTION_SCORE_BUDGET,
            hidden_size,
            vocabulary_size: 262_144,
            head_count,
            local_key_value_heads,
            global_key_value_heads,
            local_head_size: 256,
            local_window_size: if shared_count == 0 { 1024 } else { 512 },
            intermediate_size: if routed { 2112 } else { 4 * hidden_size },
            per_layer_input_size: if shared_count == 0 { 0 } else { 256 },
            expert_count: if routed { 128 } else { 0 },
            experts_per_token: if routed { 8 } else { 0 },
            expert_size: if routed { 704 } else { 0 },
            layers,
            producer_count: layer_count - shared_count,
        }
    }

    /// Returns a four-layer `F32` layout with vocabulary size 32, two local/global pairs and a four-token window. E2B
    /// and E4B reuse the first pair's history in the second pair. The reduced mixture selects two of four experts.
    pub fn reduced(variant: Gemma4Variant) -> Self {
        let shared = matches!(variant, Gemma4Variant::E2B | Gemma4Variant::E4B);
        let routed = variant == Gemma4Variant::Moe26BA4B;

        Self {
            variant,
            compute_type: DataType::F32,
            attention_score_budget: DEFAULT_ATTENTION_SCORE_BUDGET,
            hidden_size: 16,
            vocabulary_size: REDUCED_VOCABULARY_SIZE,
            head_count: 2,
            local_key_value_heads: 1,
            global_key_value_heads: 1,
            local_head_size: 4,
            local_window_size: 4,
            intermediate_size: 32,
            per_layer_input_size: if shared { 4 } else { 0 },
            expert_count: if routed { 4 } else { 0 },
            experts_per_token: if routed { 2 } else { 0 },
            expert_size: if routed { 8 } else { 0 },
            layers: [AttentionKind::Local, AttentionKind::Global].repeat(2),
            producer_count: if shared { 2 } else { 4 },
        }
    }

    /// Reads the text decoder of a released `config.json`. The embedding tables require padding identifier zero.
    /// Generation and media settings are independent of this layout and are ignored here.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigurationError::InvalidJson`] for malformed or missing required fields and
    /// [`ConfigurationError::Invalid`] for an unsupported architecture or a deviation from its released layout.
    pub fn from_json(json: &str) -> Result<Self, ConfigurationError> {
        let release: Release = serde_json::from_str(json)
            .map_err(|error| ConfigurationError::InvalidJson { message: error.to_string() })?;
        let text = release.text_config;
        let variant = match (release.model_type.as_str(), text.model_type.as_str(), text.hidden_size) {
            ("gemma4", "gemma4_text", 1536) => Gemma4Variant::E2B,
            ("gemma4", "gemma4_text", 2560) => Gemma4Variant::E4B,
            ("gemma4_unified", "gemma4_unified_text", 3840) => Gemma4Variant::Unified12B,
            ("gemma4", "gemma4_text", 2816) => Gemma4Variant::Moe26BA4B,
            ("gemma4", "gemma4_text", 5376) => Gemma4Variant::Dense31B,
            _ => {
                return Err(ConfigurationError::Invalid {
                    message: format!(
                        "unsupported model `{}` with text model `{}` and width {}",
                        release.model_type, text.model_type, text.hidden_size,
                    ),
                });
            }
        };

        let configuration = Self::new(variant);
        let last = configuration.layer_count() - 1;
        if !release.tie_word_embeddings
            || !text.tie_word_embeddings
            || text.pad_token_id != 0
            || text.vocab_size != configuration.vocabulary_size
            || text.vocab_size_per_layer_input != configuration.vocabulary_size
            || text.hidden_size_per_layer_input != configuration.per_layer_input_size
            || text.num_hidden_layers != configuration.layer_count()
            || text.layer_types != configuration.layers
            || text.num_kv_shared_layers != configuration.layer_count() - configuration.producer_count
        {
            return Err(ConfigurationError::Invalid {
                message: "embeddings or layer schedule disagree with the released decoder".to_string(),
            });
        }

        if text.attention_bias
            || text.attention_dropout != 0.0
            || text.attention_k_eq_v != configuration.key_equals_value(last)
            || text.use_bidirectional_attention.as_deref() != configuration.bidirectional_vision().then_some("vision")
            || text.head_dim != configuration.local_head_size
            || text.global_head_dim != configuration.head_size(last)
            || text.num_attention_heads != configuration.head_count
            || text.num_key_value_heads != configuration.local_key_value_heads
            || text.num_global_key_value_heads.unwrap_or(text.num_key_value_heads)
                != configuration.global_key_value_heads
            || text.sliding_window != configuration.local_window_size
            || text.max_position_embeddings != configuration.maximum_sequence_length()
        {
            return Err(ConfigurationError::Invalid {
                message: "attention settings disagree with the released decoder".to_string(),
            });
        }

        let local = text.rope_parameters.sliding_attention;
        let global = text.rope_parameters.full_attention;
        if local.rope_type != "default"
            || local.rope_theta != configuration.rotary_base(0)
            || local.partial_rotary_factor.unwrap_or(1.0) != 1.0
            || global.rope_type != "proportional"
            || global.rope_theta != configuration.rotary_base(last)
            || global.factor.unwrap_or(1.0) != 1.0
            || global.partial_rotary_factor != Some(configuration.rotary_fraction(last))
        {
            return Err(ConfigurationError::Invalid {
                message: "rotary embeddings disagree with the released decoder".to_string(),
            });
        }

        if text.hidden_activation != "gelu_pytorch_tanh"
            || text.rms_norm_eps != configuration.normalization_epsilon()
            || text.final_logit_softcapping != configuration.logit_softcap()
            || text.intermediate_size != configuration.intermediate_size
            || text.use_double_wide_mlp != (variant == Gemma4Variant::E2B)
            || text.enable_moe_block != (configuration.expert_count > 0)
            || text.num_experts.unwrap_or(0) != configuration.expert_count
            || text.top_k_experts.unwrap_or(0) != configuration.experts_per_token
            || text.moe_intermediate_size.unwrap_or(0) != configuration.expert_size
        {
            return Err(ConfigurationError::Invalid {
                message: "normalization, activation or expert settings disagree with the released decoder".to_string(),
            });
        }

        Ok(configuration)
    }

    /// Builds the four-layer draft decoder that reads the target's keys and values without writing any of its own.
    pub(super) fn assistant(&self) -> Self {
        let small = matches!(self.variant, Gemma4Variant::E2B | Gemma4Variant::E4B);
        let hidden_size = if self.is_reduced() {
            8
        } else if small {
            256
        } else {
            1024
        };

        Self {
            hidden_size,
            head_count: if small && !self.is_reduced() { 4 } else { self.head_count },
            intermediate_size: if self.is_reduced() { 16 } else { 8 * hidden_size },
            per_layer_input_size: 0,
            expert_count: 0,
            experts_per_token: 0,
            expert_size: 0,
            layers: vec![AttentionKind::Local, AttentionKind::Local, AttentionKind::Local, AttentionKind::Global],
            producer_count: 0,
            ..self.clone()
        }
    }

    /// Sets the projection and cache data type without changing the logical parameter layout.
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

    /// Returns the architecture, including for a reduced layout.
    #[inline]
    pub fn variant(&self) -> Gemma4Variant {
        self.variant
    }

    /// Returns the data type of projections and cached keys and values.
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

    /// Returns the number of decoder layers, including consumers of shared keys and values.
    #[inline]
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Returns the width of the residual stream.
    #[inline]
    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    /// Returns the number of rows in the tied embedding and output matrix.
    #[inline]
    pub fn vocabulary_size(&self) -> usize {
        self.vocabulary_size
    }

    /// Returns the number of query heads.
    #[inline]
    pub fn head_count(&self) -> usize {
        self.head_count
    }

    /// Returns whether `layer` attends within the local window.
    #[inline]
    pub fn is_local_layer(&self, layer: usize) -> bool {
        self.layers[layer] == AttentionKind::Local
    }

    /// Returns the number of key and value heads read by `layer`.
    #[inline]
    pub fn key_value_head_count(&self, layer: usize) -> usize {
        if self.is_local_layer(layer) { self.local_key_value_heads } else { self.global_key_value_heads }
    }

    /// Returns the width of each query, key and value head at `layer`.
    #[inline]
    pub fn head_size(&self, layer: usize) -> usize {
        if self.is_local_layer(layer) { self.local_head_size } else { 2 * self.local_head_size }
    }

    /// Returns the number of positions in the local attention window, including the current position.
    #[inline]
    pub fn local_window_size(&self) -> usize {
        self.local_window_size
    }

    /// Returns the maximum context length in tokens.
    #[inline]
    pub fn maximum_sequence_length(&self) -> usize {
        self.variant.maximum_sequence_length()
    }

    /// Returns the key and value producer of `layer`, or [`None`] if it produces its own keys and values.
    #[inline]
    pub fn shared_layer(&self, layer: usize) -> Option<usize> {
        // An assistant receives one view of its target's history for each of its own layers.
        if self.producer_count == 0 {
            return Some(layer);
        }
        if layer < self.producer_count {
            return None;
        }

        // Local and global attention have separate producers with different rotary embeddings and head widths.
        self.layers[..self.producer_count].iter().rposition(|&kind| kind == self.layers[layer])
    }

    /// Returns whether local attention sees later visual tokens within the same media group.
    #[inline]
    pub fn bidirectional_vision(&self) -> bool {
        self.producer_count != 0 && self.per_layer_input_size == 0
    }

    /// Returns whether values start from the raw key projection, before normalization and rotation.
    #[inline]
    pub fn key_equals_value(&self, layer: usize) -> bool {
        !matches!(self.variant, Gemma4Variant::E2B | Gemma4Variant::E4B) && !self.is_local_layer(layer)
    }

    /// Returns the frequency base of the rotary embedding at `layer`.
    #[inline]
    pub fn rotary_base(&self, layer: usize) -> f64 {
        if self.is_local_layer(layer) { 10_000.0 } else { 1_000_000.0 }
    }

    /// Returns the fraction of frequency pairs that rotate, using the whole head width in the denominator.
    #[inline]
    pub fn rotary_fraction(&self, layer: usize) -> f64 {
        if self.is_local_layer(layer) { 1.0 } else { 0.25 }
    }

    /// Returns the stabilizer added to the mean square during normalization.
    #[inline]
    pub fn normalization_epsilon(&self) -> f64 {
        1e-6
    }

    /// Returns the cap applied to logits before vocabulary normalization.
    #[inline]
    pub fn logit_softcap(&self) -> f64 {
        30.0
    }

    /// Returns the width of the dense feed-forward branch at `layer`.
    #[inline]
    pub fn intermediate_size(&self, layer: usize) -> usize {
        if self.variant == Gemma4Variant::E2B && self.producer_count != 0 && layer >= self.producer_count {
            2 * self.intermediate_size
        } else {
            self.intermediate_size
        }
    }

    /// Returns the width of each layer's additional input, or zero if the model has none.
    #[inline]
    pub fn per_layer_input_size(&self) -> usize {
        self.per_layer_input_size
    }

    /// Returns the number of routed experts per layer, or zero for dense models.
    #[inline]
    pub fn expert_count(&self) -> usize {
        self.expert_count
    }

    /// Returns the number of experts selected per token, or zero for dense models.
    #[inline]
    pub fn experts_per_token(&self) -> usize {
        self.experts_per_token
    }

    /// Returns the feed-forward width of each expert, or zero for dense models.
    #[inline]
    pub fn expert_size(&self) -> usize {
        self.expert_size
    }

    /// Returns whether media encoders should use their reduced fixture dimensions.
    pub(super) fn is_reduced(&self) -> bool {
        self.vocabulary_size == REDUCED_VOCABULARY_SIZE
    }

    /// Returns the number of vocabulary clusters of the assistant and the number of clusters that it scores per token,
    /// or [`None`] for variants whose assistant scores the whole vocabulary.
    pub(super) fn assistant_clusters(&self) -> Option<(usize, usize)> {
        matches!(self.variant, Gemma4Variant::E2B | Gemma4Variant::E4B)
            .then(|| if self.is_reduced() { (4, 2) } else { (2048, 32) })
    }
}

impl KeyValueCacheLayout for Gemma4Configuration {
    fn compute_type(&self) -> DataType {
        self.compute_type
    }

    fn maximum_sequence_length(&self) -> usize {
        self.variant.maximum_sequence_length()
    }

    fn history_count(&self) -> usize {
        self.producer_count
    }

    fn history_window(&self, index: usize) -> Option<usize> {
        self.is_local_layer(index).then_some(self.local_window_size)
    }

    fn history_head_count(&self, index: usize) -> usize {
        self.key_value_head_count(index)
    }

    fn history_head_size(&self, index: usize) -> usize {
        self.head_size(index)
    }
}

/// Decoder fields in the release wrapper. Other groups have independent processors and configurations.
#[derive(Deserialize)]
struct Release {
    model_type: String,
    tie_word_embeddings: bool,
    text_config: TextConfiguration,
}

/// Published field names and types. Releases use both spellings of the expert width.
#[derive(Deserialize)]
struct TextConfiguration {
    model_type: String,
    attention_bias: bool,
    attention_dropout: f64,
    attention_k_eq_v: bool,
    enable_moe_block: bool,
    final_logit_softcapping: f64,
    global_head_dim: usize,
    head_dim: usize,
    hidden_activation: String,
    hidden_size: usize,
    hidden_size_per_layer_input: usize,
    intermediate_size: usize,
    layer_types: Vec<AttentionKind>,
    max_position_embeddings: usize,
    #[serde(alias = "expert_intermediate_size")]
    moe_intermediate_size: Option<usize>,
    num_attention_heads: usize,
    num_experts: Option<usize>,
    num_global_key_value_heads: Option<usize>,
    num_hidden_layers: usize,
    num_key_value_heads: usize,
    num_kv_shared_layers: usize,
    #[serde(default)]
    pad_token_id: usize,
    rms_norm_eps: f64,
    rope_parameters: RotaryParameters,
    sliding_window: usize,
    tie_word_embeddings: bool,
    top_k_experts: Option<usize>,
    use_bidirectional_attention: Option<String>,
    use_double_wide_mlp: bool,
    vocab_size: usize,
    vocab_size_per_layer_input: usize,
}

/// Attention kind of one decoder layer.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Deserialize)]
enum AttentionKind {
    #[serde(rename = "sliding_attention")]
    Local,
    #[serde(rename = "full_attention")]
    Global,
}

/// Independent local and global rotary embedding settings.
#[derive(Deserialize)]
struct RotaryParameters {
    sliding_attention: RotaryEmbedding,
    full_attention: RotaryEmbedding,
}

/// Frequency base, scaling factor and active fraction of one rotary embedding.
#[derive(Deserialize)]
struct RotaryEmbedding {
    rope_type: String,
    rope_theta: f64,
    factor: Option<f64>,
    partial_rotary_factor: Option<f64>,
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use serde_json::json;

    use super::*;

    #[test]
    fn test_gemma_4_variant_maximum_sequence_length() {
        assert_eq!(Gemma4Variant::E4B.maximum_sequence_length(), 131_072);
        assert_eq!(Gemma4Variant::Unified12B.maximum_sequence_length(), 262_144);
    }

    #[test]
    fn test_gemma_4_template_from_gemma_4_variant() {
        assert_eq!(Gemma4Template::from(Gemma4Variant::E2B), Gemma4Template::E2B);
        assert_eq!(Gemma4Template::from(Gemma4Variant::E4B), Gemma4Template::E4B);
        assert_eq!(Gemma4Template::from(Gemma4Variant::Unified12B), Gemma4Template::Unified12B);
        assert_eq!(Gemma4Template::from(Gemma4Variant::Moe26BA4B), Gemma4Template::Moe26BA4B);
        assert_eq!(Gemma4Template::from(Gemma4Variant::Dense31B), Gemma4Template::Dense31B);
    }

    #[test]
    fn test_gemma_4_configuration_new() {
        for (variant, layers, width, shared) in [
            (Gemma4Variant::E2B, 35, 1536, 20),
            (Gemma4Variant::E4B, 42, 2560, 18),
            (Gemma4Variant::Unified12B, 48, 3840, 0),
            (Gemma4Variant::Moe26BA4B, 30, 2816, 0),
            (Gemma4Variant::Dense31B, 60, 5376, 0),
        ] {
            let configuration = Gemma4Configuration::new(variant);
            assert_eq!(configuration.layers.len(), layers);
            assert_eq!(configuration.hidden_size, width);
            assert_eq!(configuration.producer_count, layers - shared);
            assert!(!configuration.is_reduced());
        }
    }

    #[test]
    fn test_gemma_4_configuration_reduced() {
        let configuration = Gemma4Configuration::reduced(Gemma4Variant::E4B);
        assert!(configuration.is_reduced());
        assert_eq!(configuration.compute_type, DataType::F32);
        assert_eq!(configuration.layers, [AttentionKind::Local, AttentionKind::Global].repeat(2));
        assert_eq!(configuration.producer_count, 2);
    }

    #[test]
    fn test_gemma_4_configuration_from_json() {
        let layers = (1..=30)
            .map(|index| if index % 6 == 0 { "full_attention" } else { "sliding_attention" })
            .collect::<Vec<_>>();
        let mut release = json!({
            "model_type": "gemma4", "tie_word_embeddings": true,
            "text_config": {
                "layer_types": layers,
                "attention_bias": false,
                "attention_dropout": 0,
                "attention_k_eq_v": true,
                "enable_moe_block": true,
                "final_logit_softcapping": 30,
                "global_head_dim": 512,
                "head_dim": 256,
                "hidden_activation": "gelu_pytorch_tanh",
                "hidden_size": 2816,
                "hidden_size_per_layer_input": 0,
                "intermediate_size": 2112,
                "max_position_embeddings": 262144,
                "model_type": "gemma4_text",
                "moe_intermediate_size": 704,
                "num_attention_heads": 16,
                "num_experts": 128,
                "num_global_key_value_heads": 2,
                "num_hidden_layers": 30,
                "num_key_value_heads": 8,
                "num_kv_shared_layers": 0,
                "pad_token_id": 0,
                "rms_norm_eps": 0.000001,
                "rope_parameters": {
                    "full_attention": {
                        "partial_rotary_factor": 0.25,
                        "rope_theta": 1000000,
                        "rope_type": "proportional"
                    },
                    "sliding_attention": {
                        "rope_theta": 10000,
                        "rope_type": "default"
                    }
                },
                "sliding_window": 1024,
                "tie_word_embeddings": true,
                "top_k_experts": 8,
                "use_bidirectional_attention": "vision",
                "use_double_wide_mlp": false,
                "vocab_size": 262144,
                "vocab_size_per_layer_input": 262144
            },
        });
        assert_eq!(
            Gemma4Configuration::from_json(&release.to_string()),
            Ok(Gemma4Configuration::new(Gemma4Variant::Moe26BA4B)),
        );

        // Scaling the global rotary frequencies changes attention even when the head widths match.
        let mut scaled = release.clone();
        scaled["text_config"]["rope_parameters"]["full_attention"]["factor"] = json!(2.0);
        assert!(matches!(
            Gemma4Configuration::from_json(&scaled.to_string()),
            Err(ConfigurationError::Invalid { message })
                if message == "rotary embeddings disagree with the released decoder",
        ));

        // Both embedding lookups suppress gradients for the padding row.
        let mut shifted = release.clone();
        shifted["text_config"]["pad_token_id"] = json!(1);
        assert!(matches!(
            Gemma4Configuration::from_json(&shifted.to_string()),
            Err(ConfigurationError::Invalid { message })
                if message == "embeddings or layer schedule disagree with the released decoder",
        ));

        let mut unsupported = release.clone();
        unsupported["text_config"]["hidden_size"] = json!(1000);
        assert!(matches!(
            Gemma4Configuration::from_json(&unsupported.to_string()),
            Err(ConfigurationError::Invalid { message })
                if message == "unsupported model `gemma4` with text model `gemma4_text` and width 1000",
        ));

        let mut heads = release.clone();
        heads["text_config"]["num_attention_heads"] = json!(8);
        assert!(matches!(
            Gemma4Configuration::from_json(&heads.to_string()),
            Err(ConfigurationError::Invalid { message })
                if message == "attention settings disagree with the released decoder",
        ));

        let mut experts = release.clone();
        experts["text_config"]["top_k_experts"] = json!(4);
        assert!(matches!(
            Gemma4Configuration::from_json(&experts.to_string()),
            Err(ConfigurationError::Invalid { message })
                if message == "normalization, activation or expert settings disagree with the released decoder",
        ));

        // E2B reuses keys and values in its last 20 layers and doubles their feed-forward width.
        let mut small = release.clone();
        let text = &mut small["text_config"];
        text["layer_types"] = json!(
            (1..=35)
                .map(|index| if index % 5 == 0 { "full_attention" } else { "sliding_attention" })
                .collect::<Vec<_>>()
        );
        text["attention_k_eq_v"] = json!(false);
        text["enable_moe_block"] = json!(false);
        text["hidden_size"] = json!(1536);
        text["hidden_size_per_layer_input"] = json!(256);
        text["intermediate_size"] = json!(6144);
        text["max_position_embeddings"] = json!(131072);
        text["moe_intermediate_size"] = json!(null);
        text["num_attention_heads"] = json!(8);
        text["num_experts"] = json!(null);
        text["num_global_key_value_heads"] = json!(null);
        text["num_hidden_layers"] = json!(35);
        text["num_key_value_heads"] = json!(1);
        text["num_kv_shared_layers"] = json!(20);
        text["sliding_window"] = json!(512);
        text["top_k_experts"] = json!(null);
        text["use_bidirectional_attention"] = json!(null);
        text["use_double_wide_mlp"] = json!(true);
        assert_eq!(
            Gemma4Configuration::from_json(&small.to_string()),
            Ok(Gemma4Configuration::new(Gemma4Variant::E2B)),
        );

        // A checkpoint can have the right dimensions but use a different attention schedule.
        release["text_config"]["layer_types"][0] = json!("full_attention");
        assert!(matches!(
            Gemma4Configuration::from_json(&release.to_string()),
            Err(ConfigurationError::Invalid { message })
                if message == "embeddings or layer schedule disagree with the released decoder",
        ));

        release["text_config"]["attention_bias"] = json!("false");
        assert!(matches!(
            Gemma4Configuration::from_json(&release.to_string()),
            Err(ConfigurationError::InvalidJson { .. }),
        ));
    }

    #[test]
    fn test_gemma_4_configuration_with_compute_type() {
        let configuration = Gemma4Configuration::new(Gemma4Variant::Dense31B);
        assert_eq!(configuration.clone().with_compute_type(DataType::F32).unwrap().compute_type, DataType::F32);
        assert!(matches!(
            configuration.with_compute_type(DataType::I32),
            Err(ConfigurationError::Invalid { message })
                if message == "expected `f32` or `bf16` computation but got `i32`",
        ));
    }

    #[test]
    fn test_gemma_4_configuration_with_attention_score_budget() {
        let configuration = Gemma4Configuration::new(Gemma4Variant::Dense31B);
        assert_eq!(configuration.with_attention_score_budget(0).attention_score_budget(), 0);
    }

    #[test]
    fn test_gemma_4_configuration_variant() {
        let configuration = Gemma4Configuration::new(Gemma4Variant::Dense31B);
        assert_eq!(configuration.variant(), Gemma4Variant::Dense31B);
    }

    #[test]
    fn test_gemma_4_configuration_compute_type() {
        let configuration = Gemma4Configuration::new(Gemma4Variant::E2B);
        assert_eq!(configuration.compute_type(), DataType::BF16);
    }

    #[test]
    fn test_gemma_4_configuration_attention_score_budget() {
        let configuration = Gemma4Configuration::new(Gemma4Variant::Dense31B);
        assert_eq!(configuration.attention_score_budget(), 128 * 1024 * 1024);
    }

    #[test]
    fn test_gemma_4_configuration_layer_count() {
        let configuration = Gemma4Configuration::new(Gemma4Variant::E2B);
        assert_eq!(configuration.layer_count(), 35);
    }

    #[test]
    fn test_gemma_4_configuration_hidden_size() {
        let configuration = Gemma4Configuration::new(Gemma4Variant::Moe26BA4B);
        assert_eq!(configuration.hidden_size(), 2816);
    }

    #[test]
    fn test_gemma_4_configuration_vocabulary_size() {
        let configuration = Gemma4Configuration::new(Gemma4Variant::E4B);
        assert_eq!(configuration.vocabulary_size(), 262_144);
    }

    #[test]
    fn test_gemma_4_configuration_head_count() {
        let configuration = Gemma4Configuration::new(Gemma4Variant::Dense31B);
        assert_eq!(configuration.head_count(), 32);
    }

    #[test]
    fn test_gemma_4_configuration_is_local_layer() {
        let configuration = Gemma4Configuration::new(Gemma4Variant::E2B);
        assert_eq!([3, 4, 5].map(|layer| configuration.is_local_layer(layer)), [true, false, true]);
    }

    #[test]
    fn test_gemma_4_configuration_key_value_head_count() {
        let configuration = Gemma4Configuration::new(Gemma4Variant::Unified12B);
        assert_eq!([4, 5].map(|layer| configuration.key_value_head_count(layer)), [8, 1]);
    }

    #[test]
    fn test_gemma_4_configuration_head_size() {
        let configuration = Gemma4Configuration::new(Gemma4Variant::E4B);
        assert_eq!([4, 5].map(|layer| configuration.head_size(layer)), [256, 512]);
    }

    #[test]
    fn test_gemma_4_configuration_local_window_size() {
        let configuration = Gemma4Configuration::new(Gemma4Variant::E4B);
        assert_eq!(configuration.local_window_size(), 512);
    }

    #[test]
    fn test_gemma_4_configuration_maximum_sequence_length() {
        let configuration = Gemma4Configuration::new(Gemma4Variant::Dense31B);
        assert_eq!(configuration.maximum_sequence_length(), 262_144);

        let assistant = Gemma4Configuration::new(Gemma4Variant::E2B).assistant();
        assert_eq!(assistant.maximum_sequence_length(), 131_072);
    }

    #[test]
    fn test_gemma_4_configuration_shared_layer() {
        let configuration = Gemma4Configuration::new(Gemma4Variant::E2B);
        assert_eq!([14, 15, 34].map(|layer| configuration.shared_layer(layer)), [None, Some(13), Some(14)]);
        assert_eq!(Gemma4Configuration::new(Gemma4Variant::Dense31B).shared_layer(59), None);
    }

    #[test]
    fn test_gemma_4_configuration_bidirectional_vision() {
        let configuration = Gemma4Configuration::new(Gemma4Variant::Unified12B);
        assert!(configuration.bidirectional_vision());
        assert!(!Gemma4Configuration::new(Gemma4Variant::E2B).bidirectional_vision());
    }

    #[test]
    fn test_gemma_4_configuration_key_equals_value() {
        let configuration = Gemma4Configuration::new(Gemma4Variant::Moe26BA4B);
        assert_eq!([4, 5].map(|layer| configuration.key_equals_value(layer)), [false, true]);

        let assistant = Gemma4Configuration::new(Gemma4Variant::E4B).assistant();
        assert!(!assistant.key_equals_value(3));
    }

    #[test]
    fn test_gemma_4_configuration_rotary_base() {
        let configuration = Gemma4Configuration::new(Gemma4Variant::Dense31B);
        assert_eq!([4, 5].map(|layer| configuration.rotary_base(layer)), [10_000.0, 1_000_000.0]);
    }

    #[test]
    fn test_gemma_4_configuration_rotary_fraction() {
        let configuration = Gemma4Configuration::new(Gemma4Variant::E2B);
        assert_eq!([3, 4].map(|layer| configuration.rotary_fraction(layer)), [1.0, 0.25]);
    }

    #[test]
    fn test_gemma_4_configuration_normalization_epsilon() {
        let configuration = Gemma4Configuration::new(Gemma4Variant::E2B);
        assert_eq!(configuration.normalization_epsilon(), 1e-6);
    }

    #[test]
    fn test_gemma_4_configuration_logit_softcap() {
        let configuration = Gemma4Configuration::new(Gemma4Variant::E4B);
        assert_eq!(configuration.logit_softcap(), 30.0);
    }

    #[test]
    fn test_gemma_4_configuration_intermediate_size() {
        let configuration = Gemma4Configuration::new(Gemma4Variant::E2B);
        assert_eq!([14, 15].map(|layer| configuration.intermediate_size(layer)), [6144, 12288]);
    }

    #[test]
    fn test_gemma_4_configuration_per_layer_input_size() {
        let configuration = Gemma4Configuration::new(Gemma4Variant::E4B);
        assert_eq!(configuration.per_layer_input_size(), 256);
    }

    #[test]
    fn test_gemma_4_configuration_expert_count() {
        let configuration = Gemma4Configuration::new(Gemma4Variant::Moe26BA4B);
        assert_eq!(configuration.expert_count(), 128);
    }

    #[test]
    fn test_gemma_4_configuration_experts_per_token() {
        let configuration = Gemma4Configuration::new(Gemma4Variant::Moe26BA4B);
        assert_eq!(configuration.experts_per_token(), 8);
    }

    #[test]
    fn test_gemma_4_configuration_expert_size() {
        let configuration = Gemma4Configuration::new(Gemma4Variant::Moe26BA4B);
        assert_eq!(configuration.expert_size(), 704);
    }

    #[test]
    fn test_gemma_4_configuration_assistant_clusters() {
        assert_eq!(Gemma4Configuration::new(Gemma4Variant::E2B).assistant_clusters(), Some((2048, 32)));
        assert_eq!(Gemma4Configuration::reduced(Gemma4Variant::E4B).assistant_clusters(), Some((4, 2)));
        assert_eq!(Gemma4Configuration::new(Gemma4Variant::Dense31B).assistant_clusters(), None);
    }

    #[test]
    fn test_gemma_4_configuration_history_count() {
        // Layers that reuse keys and values have no history of their own.
        assert_eq!(Gemma4Configuration::new(Gemma4Variant::E2B).history_count(), 15);
        assert_eq!(Gemma4Configuration::reduced(Gemma4Variant::E4B).history_count(), 2);
        assert_eq!(Gemma4Configuration::reduced(Gemma4Variant::Dense31B).history_count(), 4);
    }

    #[test]
    fn test_gemma_4_configuration_history_window() {
        let configuration = Gemma4Configuration::reduced(Gemma4Variant::E4B);
        assert_eq!([0, 1].map(|index| configuration.history_window(index)), [Some(4), None]);
    }

    #[test]
    fn test_gemma_4_configuration_history_head_count() {
        let configuration = Gemma4Configuration::new(Gemma4Variant::Unified12B);
        assert_eq!([4, 5].map(|index| configuration.history_head_count(index)), [8, 1]);
    }

    #[test]
    fn test_gemma_4_configuration_history_head_size() {
        // Global histories have twice the head width of local ones.
        let configuration = Gemma4Configuration::reduced(Gemma4Variant::E4B);
        assert_eq!([0, 1].map(|index| configuration.history_head_size(index)), [4, 8]);
    }
}
