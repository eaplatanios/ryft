//! Validated text decoder layout for Muse Glimmer 1.5.
//!
//! Use [`MuseGlimmer1_5Configuration::new`] for the released 30B weights and [`MuseGlimmer1_5Configuration::reduced`]
//! to exercise the same layer schedule on small arrays. [`MuseGlimmer1_5Configuration::from_json`] checks a release's
//! layer schedule, projection sizes, normalization, rotary embeddings and output scaling before any weights are read.

use ryft_core::DataType;
use ryft_sequences::renderers::muse_glimmer_1_5::MAXIMUM_SEQUENCE_LENGTH;
use serde::Deserialize;

use crate::ConfigurationError;
use crate::attention::DEFAULT_ATTENTION_SCORE_BUDGET;
use crate::cache::KeyValueCacheLayout;
use crate::errors::validate_compute_type;

/// Number of consecutive layers in the repeated attention schedule. The last layer of each period attends globally.
const PERIOD: usize = 4;

/// Dimensions, attention schedule and compute precision of the Muse Glimmer 1.5 text decoder.
///
/// Layer indices are in `0..layer_count`. Every layer produces its own keys and values. Three local layers with rotary
/// embeddings precede each global layer, which has no position embedding at all.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MuseGlimmer1_5Configuration {
    /// Data type of projections and cached keys and values.
    compute_type: DataType,

    /// Byte budget for the `F32` scores of one query block.
    attention_score_budget: usize,

    /// Width of the residual stream.
    hidden_size: usize,

    /// Number of rows in the embedding and in the separate output projection.
    vocabulary_size: usize,

    /// Number of query heads.
    head_count: usize,

    /// Number of key and value heads.
    key_value_head_count: usize,

    /// Width of each query, key and value head.
    head_size: usize,

    /// Number of positions in the local attention window, including the current position.
    local_window_size: usize,

    /// Width of the feed-forward layers.
    intermediate_size: usize,

    /// Attention kind of each decoder layer.
    layers: Vec<AttentionKind>,
}

impl MuseGlimmer1_5Configuration {
    /// Returns the released 30B layout with `BF16` projections.
    pub fn new() -> Self {
        Self {
            compute_type: DataType::BF16,
            attention_score_budget: DEFAULT_ATTENTION_SCORE_BUDGET,
            hidden_size: 6656,
            vocabulary_size: 202_048,
            head_count: 32,
            key_value_head_count: 2,
            head_size: 128,
            local_window_size: 2048,
            intermediate_size: 19_968,
            layers: schedule(52),
        }
    }

    /// Returns a four-layer `F32` layout with vocabulary size 32, three local layers with a four-token window followed
    /// by one global layer, and four query heads that share two key and value heads.
    pub fn reduced() -> Self {
        Self {
            compute_type: DataType::F32,
            attention_score_budget: DEFAULT_ATTENTION_SCORE_BUDGET,
            hidden_size: 16,
            vocabulary_size: 32,
            head_count: 4,
            key_value_head_count: 2,
            head_size: 8,
            local_window_size: 4,
            intermediate_size: 32,
            layers: schedule(PERIOD),
        }
    }

    /// Reads the text decoder of a released `config.json`. Generation, padding and vision settings are independent of
    /// this layout and are ignored here.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigurationError::InvalidJson`] for malformed or missing required fields and
    /// [`ConfigurationError::Invalid`] for an unsupported architecture or a deviation from the released layout.
    pub fn from_json(json: &str) -> Result<Self, ConfigurationError> {
        let release: Release = serde_json::from_str(json)
            .map_err(|error| ConfigurationError::InvalidJson { message: error.to_string() })?;
        let text = release.text_config;
        if release.model_type != "muse_glimmer" || text.model_type != "muse_glimmer_text" {
            return Err(ConfigurationError::Invalid {
                message: format!("unsupported model `{}` with text model `{}`", release.model_type, text.model_type),
            });
        }

        let configuration = Self::new();
        if text.tie_word_embeddings
            || text.vocab_size != configuration.vocabulary_size
            || text.hidden_size != configuration.hidden_size
            || text.num_hidden_layers != configuration.layer_count()
            || text.layer_types != configuration.layers
        {
            return Err(ConfigurationError::Invalid {
                message: "embeddings or layer schedule disagree with the released decoder".to_string(),
            });
        }

        if text.attention_bias
            || text.attention_dropout != 0.0
            || text.head_dim != configuration.head_size
            || text.num_attention_heads != configuration.head_count
            || text.num_key_value_heads != configuration.key_value_head_count
            || text.sliding_window != configuration.local_window_size
            || text.max_position_embeddings != configuration.maximum_sequence_length()
            || text.qk_scale_factor != configuration.query_scale()
        {
            return Err(ConfigurationError::Invalid {
                message: "attention settings disagree with the released decoder".to_string(),
            });
        }

        // Global layers carry a zero frequency base, which disables their rotary embedding.
        let bases = (0..configuration.layer_count())
            .map(|layer| if configuration.is_local_layer(layer) { configuration.rotary_base() } else { 0.0 })
            .collect::<Vec<_>>();
        if text.rope_parameters.rope_type != "default"
            || text.rope_parameters.rope_theta != configuration.rotary_base()
            || text.layer_rope_theta != bases
        {
            return Err(ConfigurationError::Invalid {
                message: "rotary embeddings disagree with the released decoder".to_string(),
            });
        }

        if text.hidden_activation != "silu"
            || text.rms_norm_eps != configuration.normalization_epsilon()
            || text.post_norm_eps != configuration.post_normalization_epsilon()
            || text.intermediate_size != configuration.intermediate_size
            || text.output_multiplier != configuration.output_multiplier()
            || text.final_logit_softcapping != configuration.logit_softcap()
        {
            return Err(ConfigurationError::Invalid {
                message: "normalization, activation or output settings disagree with the released decoder".to_string(),
            });
        }

        Ok(configuration)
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
    /// [`Self::attention_score_budget`]). Set it to zero to tile every eligible global read.
    pub fn with_attention_score_budget(mut self, bytes: usize) -> Self {
        self.attention_score_budget = bytes;
        self
    }

    /// Returns the data type of projections and cached keys and values.
    #[inline]
    pub fn compute_type(&self) -> DataType {
        self.compute_type
    }

    /// Returns the byte budget for the `F32` scores of one query block across all batch rows and query heads. The
    /// default is 128 MiB. Local windows always use a single softmax. Other buffers and gradients can require
    /// additional memory.
    #[inline]
    pub fn attention_score_budget(&self) -> usize {
        self.attention_score_budget
    }

    /// Returns the number of decoder layers.
    #[inline]
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Returns the width of the residual stream.
    #[inline]
    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    /// Returns the number of rows in the embedding and in the separate output projection.
    #[inline]
    pub fn vocabulary_size(&self) -> usize {
        self.vocabulary_size
    }

    /// Returns the number of query heads.
    #[inline]
    pub fn head_count(&self) -> usize {
        self.head_count
    }

    /// Returns the number of key and value heads, each of which serves an equal share of the query heads.
    #[inline]
    pub fn key_value_head_count(&self) -> usize {
        self.key_value_head_count
    }

    /// Returns the width of each query, key and value head.
    #[inline]
    pub fn head_size(&self) -> usize {
        self.head_size
    }

    /// Returns whether `layer` attends within the local window and rotates its queries and keys.
    #[inline]
    pub fn is_local_layer(&self, layer: usize) -> bool {
        self.layers[layer] == AttentionKind::Local
    }

    /// Returns the number of positions in the local attention window, including the current position.
    #[inline]
    pub fn local_window_size(&self) -> usize {
        self.local_window_size
    }

    /// Returns the maximum context length in tokens.
    #[inline]
    pub fn maximum_sequence_length(&self) -> usize {
        MAXIMUM_SEQUENCE_LENGTH
    }

    /// Returns the width of the feed-forward layers.
    #[inline]
    pub fn intermediate_size(&self) -> usize {
        self.intermediate_size
    }

    /// Returns the stabilizer of the embedding, query, key, output and pre-normalizations.
    #[inline]
    pub fn normalization_epsilon(&self) -> f64 {
        1e-5
    }

    /// Returns the stabilizer of the normalizations applied to the attention and feed-forward outputs.
    #[inline]
    pub fn post_normalization_epsilon(&self) -> f64 {
        1e-8
    }

    /// Returns the frequency base of the rotary embedding of local layers.
    #[inline]
    pub fn rotary_base(&self) -> f64 {
        500_000.0
    }

    /// Returns the factor applied to normalized queries on top of the inverse square root of the head size.
    #[inline]
    pub fn query_scale(&self) -> f64 {
        3.87
    }

    /// Returns the factor applied to logits before the soft cap, which is `1 / sqrt(26)` for the release.
    #[inline]
    pub fn output_multiplier(&self) -> f64 {
        0.19611613513818404
    }

    /// Returns the cap applied to scaled logits before vocabulary normalization.
    #[inline]
    pub fn logit_softcap(&self) -> f64 {
        20.0
    }
}

impl Default for MuseGlimmer1_5Configuration {
    fn default() -> Self {
        Self::new()
    }
}

impl KeyValueCacheLayout for MuseGlimmer1_5Configuration {
    fn compute_type(&self) -> DataType {
        self.compute_type
    }

    fn maximum_sequence_length(&self) -> usize {
        MAXIMUM_SEQUENCE_LENGTH
    }

    fn history_count(&self) -> usize {
        self.layers.len()
    }

    fn history_window(&self, index: usize) -> Option<usize> {
        self.is_local_layer(index).then_some(self.local_window_size)
    }

    fn history_head_count(&self, index: usize) -> usize {
        let _ = index;
        self.key_value_head_count
    }

    fn history_head_size(&self, index: usize) -> usize {
        let _ = index;
        self.head_size
    }
}

/// Decoder fields in the release wrapper. The vision encoder and adapter have independent configurations.
#[derive(Deserialize)]
struct Release {
    model_type: String,
    text_config: TextConfiguration,
}

/// Published field names and types of the text decoder.
#[derive(Deserialize)]
struct TextConfiguration {
    model_type: String,
    attention_bias: bool,
    attention_dropout: f64,
    final_logit_softcapping: f64,
    head_dim: usize,
    hidden_activation: String,
    hidden_size: usize,
    intermediate_size: usize,
    layer_rope_theta: Vec<f64>,
    layer_types: Vec<AttentionKind>,
    max_position_embeddings: usize,
    num_attention_heads: usize,
    num_hidden_layers: usize,
    num_key_value_heads: usize,
    output_multiplier: f64,
    post_norm_eps: f64,
    qk_scale_factor: f64,
    rms_norm_eps: f64,
    rope_parameters: RotaryEmbedding,
    sliding_window: usize,
    tie_word_embeddings: bool,
    vocab_size: usize,
}

/// Attention kind of one decoder layer.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Deserialize)]
enum AttentionKind {
    /// Causal attention within the local window, with rotary embeddings.
    #[serde(rename = "sliding_attention")]
    Local,

    /// Causal attention over the whole prefix, without a position embedding.
    #[serde(rename = "full_attention")]
    Global,
}

/// Type and frequency base of the rotary embedding of local layers.
#[derive(Deserialize)]
struct RotaryEmbedding {
    rope_type: String,
    rope_theta: f64,
}

/// Returns `layer_count` layers in which every [`PERIOD`]th layer is global.
fn schedule(layer_count: usize) -> Vec<AttentionKind> {
    (1..=layer_count)
        .map(|index| if index % PERIOD == 0 { AttentionKind::Global } else { AttentionKind::Local })
        .collect()
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use serde_json::json;

    use super::*;

    /// Layer schedule of one period, which the release repeats 13 times.
    const PERIOD_LAYERS: [AttentionKind; PERIOD] =
        [AttentionKind::Local, AttentionKind::Local, AttentionKind::Local, AttentionKind::Global];

    #[test]
    fn test_muse_glimmer_1_5_configuration_new() {
        let configuration = MuseGlimmer1_5Configuration::new();
        assert_eq!(configuration.compute_type, DataType::BF16);
        assert_eq!(configuration.layers, PERIOD_LAYERS.repeat(13));
        assert_eq!(configuration.intermediate_size, 19_968);
    }

    #[test]
    fn test_muse_glimmer_1_5_configuration_reduced() {
        let configuration = MuseGlimmer1_5Configuration::reduced();
        assert_eq!(configuration.compute_type, DataType::F32);
        assert_eq!(configuration.layers, PERIOD_LAYERS);
        assert_eq!(configuration.local_window_size, 4);
    }

    #[test]
    fn test_muse_glimmer_1_5_configuration_from_json() {
        // The release `config.json` with its layer arrays expanded. Its vision settings are ignored.
        let globals = (1..=52).map(|index| index % 4 == 0).collect::<Vec<_>>();
        let bases = globals.iter().map(|&global| if global { 0.0 } else { 500000.0 }).collect::<Vec<_>>();
        let mut release = json!({
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "model_type": "muse_glimmer",
            "text_config": {
                "attention_bias": false,
                "attention_dropout": 0.0,
                "bos_token_id": 200000,
                "eos_token_id": 200001,
                "final_logit_softcapping": 20.0,
                "head_dim": 128,
                "hidden_activation": "silu",
                "hidden_size": 6656,
                "initializer_range": 0.02,
                "intermediate_size": 19968,
                "layer_rope_theta": bases,
                "layer_types": globals
                    .iter()
                    .map(|&global| if global { "full_attention" } else { "sliding_attention" })
                    .collect::<Vec<_>>(),
                "max_position_embeddings": 1048576,
                "model_type": "muse_glimmer_text",
                "num_attention_heads": 32,
                "num_hidden_layers": 52,
                "num_key_value_heads": 2,
                "output_multiplier": 0.19611613513818404,
                "pad_token_id": 200018,
                "post_norm_eps": 1e-08,
                "qk_scale_factor": 3.87,
                "rms_norm_eps": 1e-05,
                "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
                "sliding_window": 2048,
                "tie_word_embeddings": false,
                "use_cache": true,
                "vocab_size": 202048
            },
            "vision_config": {"hidden_size": 1536, "num_hidden_layers": 50},
        });
        assert_eq!(
            MuseGlimmer1_5Configuration::from_json(&release.to_string()),
            Ok(MuseGlimmer1_5Configuration::new()),
        );

        let mut unsupported = release.clone();
        unsupported["text_config"]["model_type"] = json!("llama4_text");
        assert!(matches!(
            MuseGlimmer1_5Configuration::from_json(&unsupported.to_string()),
            Err(ConfigurationError::Invalid { message })
                if message == "unsupported model `muse_glimmer` with text model `llama4_text`",
        ));

        // A tied output projection would share one parameter between the embedding and the head.
        let mut tied = release.clone();
        tied["text_config"]["tie_word_embeddings"] = json!(true);
        assert!(matches!(
            MuseGlimmer1_5Configuration::from_json(&tied.to_string()),
            Err(ConfigurationError::Invalid { message })
                if message == "embeddings or layer schedule disagree with the released decoder",
        ));

        let mut heads = release.clone();
        heads["text_config"]["num_key_value_heads"] = json!(8);
        assert!(matches!(
            MuseGlimmer1_5Configuration::from_json(&heads.to_string()),
            Err(ConfigurationError::Invalid { message })
                if message == "attention settings disagree with the released decoder",
        ));

        // A global layer with a rotary embedding would change attention even though the schedule matches.
        let mut rotated = release.clone();
        rotated["text_config"]["layer_rope_theta"][3] = json!(500000.0);
        assert!(matches!(
            MuseGlimmer1_5Configuration::from_json(&rotated.to_string()),
            Err(ConfigurationError::Invalid { message })
                if message == "rotary embeddings disagree with the released decoder",
        ));

        let mut multiplier = release.clone();
        multiplier["text_config"]["output_multiplier"] = json!(1.0);
        assert!(matches!(
            MuseGlimmer1_5Configuration::from_json(&multiplier.to_string()),
            Err(ConfigurationError::Invalid { message })
                if message == "normalization, activation or output settings disagree with the released decoder",
        ));

        release["text_config"]["layer_types"][0] = json!("full_attention");
        assert!(matches!(
            MuseGlimmer1_5Configuration::from_json(&release.to_string()),
            Err(ConfigurationError::Invalid { message })
                if message == "embeddings or layer schedule disagree with the released decoder",
        ));

        release["text_config"]["layer_types"][0] = json!("chunked_attention");
        assert!(matches!(
            MuseGlimmer1_5Configuration::from_json(&release.to_string()),
            Err(ConfigurationError::InvalidJson { message })
                if message.starts_with("unknown variant `chunked_attention`"),
        ));
    }

    #[test]
    fn test_muse_glimmer_1_5_configuration_with_compute_type() {
        let configuration = MuseGlimmer1_5Configuration::new();
        assert_eq!(configuration.clone().with_compute_type(DataType::F32).unwrap().compute_type, DataType::F32);
        assert!(matches!(
            configuration.with_compute_type(DataType::F16),
            Err(ConfigurationError::Invalid { message })
                if message == "expected `f32` or `bf16` computation but got `f16`",
        ));
    }

    #[test]
    fn test_muse_glimmer_1_5_configuration_with_attention_score_budget() {
        let configuration = MuseGlimmer1_5Configuration::new();
        assert_eq!(configuration.with_attention_score_budget(0).attention_score_budget(), 0);
    }

    #[test]
    fn test_muse_glimmer_1_5_configuration_compute_type() {
        assert_eq!(MuseGlimmer1_5Configuration::new().compute_type(), DataType::BF16);
    }

    #[test]
    fn test_muse_glimmer_1_5_configuration_attention_score_budget() {
        assert_eq!(MuseGlimmer1_5Configuration::new().attention_score_budget(), 128 * 1024 * 1024);
    }

    #[test]
    fn test_muse_glimmer_1_5_configuration_layer_count() {
        assert_eq!(MuseGlimmer1_5Configuration::new().layer_count(), 52);
    }

    #[test]
    fn test_muse_glimmer_1_5_configuration_hidden_size() {
        assert_eq!(MuseGlimmer1_5Configuration::new().hidden_size(), 6656);
    }

    #[test]
    fn test_muse_glimmer_1_5_configuration_vocabulary_size() {
        assert_eq!(MuseGlimmer1_5Configuration::new().vocabulary_size(), 202_048);
    }

    #[test]
    fn test_muse_glimmer_1_5_configuration_head_count() {
        assert_eq!(MuseGlimmer1_5Configuration::new().head_count(), 32);
    }

    #[test]
    fn test_muse_glimmer_1_5_configuration_key_value_head_count() {
        assert_eq!(MuseGlimmer1_5Configuration::new().key_value_head_count(), 2);
    }

    #[test]
    fn test_muse_glimmer_1_5_configuration_head_size() {
        assert_eq!(MuseGlimmer1_5Configuration::new().head_size(), 128);
    }

    #[test]
    fn test_muse_glimmer_1_5_configuration_is_local_layer() {
        let configuration = MuseGlimmer1_5Configuration::new();
        assert_eq!([2, 3, 4, 51].map(|layer| configuration.is_local_layer(layer)), [true, false, true, false]);
    }

    #[test]
    fn test_muse_glimmer_1_5_configuration_local_window_size() {
        assert_eq!(MuseGlimmer1_5Configuration::new().local_window_size(), 2048);
    }

    #[test]
    fn test_muse_glimmer_1_5_configuration_maximum_sequence_length() {
        assert_eq!(MuseGlimmer1_5Configuration::reduced().maximum_sequence_length(), 1_048_576);
    }

    #[test]
    fn test_muse_glimmer_1_5_configuration_intermediate_size() {
        assert_eq!(MuseGlimmer1_5Configuration::reduced().intermediate_size(), 32);
    }

    #[test]
    fn test_muse_glimmer_1_5_configuration_normalization_epsilon() {
        assert_eq!(MuseGlimmer1_5Configuration::new().normalization_epsilon(), 1e-5);
    }

    #[test]
    fn test_muse_glimmer_1_5_configuration_post_normalization_epsilon() {
        assert_eq!(MuseGlimmer1_5Configuration::new().post_normalization_epsilon(), 1e-8);
    }

    #[test]
    fn test_muse_glimmer_1_5_configuration_rotary_base() {
        assert_eq!(MuseGlimmer1_5Configuration::new().rotary_base(), 500_000.0);
    }

    #[test]
    fn test_muse_glimmer_1_5_configuration_query_scale() {
        assert_eq!(MuseGlimmer1_5Configuration::new().query_scale(), 3.87);
    }

    #[test]
    fn test_muse_glimmer_1_5_configuration_output_multiplier() {
        let multiplier = MuseGlimmer1_5Configuration::new().output_multiplier();
        assert!((multiplier - (256.0f64 / 6656.0).sqrt()).abs() < 1e-15);
    }

    #[test]
    fn test_muse_glimmer_1_5_configuration_logit_softcap() {
        assert_eq!(MuseGlimmer1_5Configuration::new().logit_softcap(), 20.0);
    }

    #[test]
    fn test_muse_glimmer_1_5_configuration_history_count() {
        // Every layer produces its own keys and values.
        assert_eq!(MuseGlimmer1_5Configuration::new().history_count(), 52);
    }

    #[test]
    fn test_muse_glimmer_1_5_configuration_history_window() {
        let configuration = MuseGlimmer1_5Configuration::reduced();
        assert_eq!([2, 3].map(|index| configuration.history_window(index)), [Some(4), None]);
    }

    #[test]
    fn test_muse_glimmer_1_5_configuration_history_head_count() {
        assert_eq!(MuseGlimmer1_5Configuration::new().history_head_count(3), 2);
    }

    #[test]
    fn test_muse_glimmer_1_5_configuration_history_head_size() {
        assert_eq!(MuseGlimmer1_5Configuration::new().history_head_size(0), 128);
    }
}
