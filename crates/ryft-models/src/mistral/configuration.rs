//! Validated decoder layouts for Mistral 5.
//!
//! Use [`Mistral5Configuration::nano`] for the Nano release and [`Mistral5Configuration::reduced`] to exercise every
//! block type on small arrays. [`Mistral5Configuration::from_json`] reads the `params.json` file of a release and
//! rejects the features that this implementation does not support before any weights are read.

use ryft_core::DataType;
use ryft_sequences::renderers::mistral_5::MAXIMUM_SEQUENCE_LENGTH;
use serde::Deserialize;

use crate::ConfigurationError;
use crate::cache::KeyValueCacheLayout;
use crate::errors::validate_compute_type;

/// Layer pattern of Mistral 5 Nano, with 40 blocks in 72 sublayers.
const NANO_PATTERN: &str = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

/// Sequence mixer of a Mistral 5 block.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum Mistral5MixerKind {
    /// Gated DeltaProduct recurrence, written `M` in the layer pattern of a release.
    DeltaProduct,

    /// Multi-query attention over the keys that a lightning indexer selects, written `*` in the layer pattern.
    SparseAttention,
}

/// Feed-forward branch of a Mistral 5 block.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum Mistral5FeedForwardKind {
    /// Dense two-layer feed-forward network, written `-` in the layer pattern of a release.
    Dense,

    /// Routed latent experts plus one shared expert, written `E` in the layer pattern.
    Experts,
}

/// Dimensions, block schedule and compute precision of a Mistral 5 decoder.
///
/// A release describes its decoder as a pattern of sublayers. Every mixer sublayer starts a block, and the feed-forward
/// sublayer that follows it, if any, belongs to the same block. Block indices are in `0..block_count`. Checkpoint names
/// use the sublayer index of the mixer of a block, except that the dense feed-forward weights use their own sublayer
/// index.
///
/// The residual is wide: every block reads a learned mixture of several residual streams and writes its outputs back to
/// all of them with learned gains and retention factors.
#[derive(Clone, Debug, PartialEq)]
pub struct Mistral5Configuration {
    /// Data type of the projections, the residual streams and the cached keys and values.
    compute_type: DataType,

    /// Width of each residual stream.
    hidden_size: usize,

    /// Number of token identifiers.
    vocabulary_size: usize,

    /// Largest number of tokens in one document.
    maximum_sequence_length: usize,

    /// Blocks in execution order.
    blocks: Vec<BlockLayout>,

    /// Stabilizer of every root mean square normalization.
    normalization_epsilon: f64,

    /// Number of residual streams.
    residual_count: usize,

    /// Largest fraction of a residual stream that a write can forget.
    maximum_forget: f64,

    /// Number of attention query heads.
    head_count: usize,

    /// Width of each attention head, including the single key and value head.
    head_size: usize,

    /// Number of indexer heads.
    indexer_head_count: usize,

    /// Width of each indexer head and of the shared indexer key.
    indexer_head_size: usize,

    /// Number of keys that the indexer selects for every query.
    indexer_top_k: usize,

    /// Stabilizer of the indexer layer normalizations.
    indexer_epsilon: f64,

    /// Number of DeltaProduct heads, which is shared by queries, keys and values.
    delta_head_count: usize,

    /// Width of each DeltaProduct query and key head.
    delta_key_size: usize,

    /// Width of each DeltaProduct value head.
    delta_value_size: usize,

    /// Number of Householder updates that each token applies to a DeltaProduct state.
    householder_count: usize,

    /// Number of taps of the short convolution of the DeltaProduct queries, keys and values.
    convolution_width: usize,

    /// Hidden width of the dense feed-forward networks.
    feed_forward_size: usize,

    /// Number of routed experts.
    expert_count: usize,

    /// Number of routed experts that every token selects.
    experts_per_token: usize,

    /// Sum of the routing weights of the selected experts of every token.
    route_scale: f64,

    /// Hidden width of each routed expert.
    expert_size: usize,

    /// Width of the latent space in which the routed experts operate.
    expert_latent_size: usize,

    /// Hidden width of the shared expert.
    shared_expert_size: usize,

    /// Bound of the soft clamp applied before the squared rectified linear activation.
    activation_clamp: f64,
}

impl Mistral5Configuration {
    /// Returns the layout of Mistral 5 Nano with `BF16` projections.
    pub fn nano() -> Self {
        Self {
            compute_type: DataType::BF16,
            hidden_size: 3072,
            vocabulary_size: 262_144,
            maximum_sequence_length: MAXIMUM_SEQUENCE_LENGTH,
            blocks: parse_pattern(NANO_PATTERN).unwrap(),
            normalization_epsilon: 1e-5,
            residual_count: 3,
            maximum_forget: 0.1,
            head_count: 16,
            head_size: 256,
            indexer_head_count: 4,
            indexer_head_size: 128,
            indexer_top_k: 2048,
            indexer_epsilon: 1e-6,
            delta_head_count: 24,
            delta_key_size: 128,
            delta_value_size: 64,
            householder_count: 3,
            convolution_width: 4,
            feed_forward_size: 12_288,
            expert_count: 512,
            experts_per_token: 10,
            route_scale: 3.16,
            expert_size: 4096,
            expert_latent_size: 768,
            shared_expert_size: 4096,
            activation_clamp: 16.0,
        }
    }

    /// Returns an `F32` layout with vocabulary size 32 and the pattern `M-*EMEM`, i.e., a DeltaProduct block with a
    /// dense feed-forward network, a sparse attention block with experts, a DeltaProduct block with experts and a
    /// DeltaProduct block without a feed-forward network. The indexer selects three keys, so sequences of four or more
    /// tokens exercise the sparse attention path.
    pub fn reduced() -> Self {
        Self {
            compute_type: DataType::F32,
            hidden_size: 16,
            vocabulary_size: 32,
            maximum_sequence_length: 64,
            blocks: parse_pattern("M-*EMEM").unwrap(),
            head_count: 2,
            head_size: 4,
            indexer_head_count: 2,
            indexer_head_size: 4,
            indexer_top_k: 3,
            delta_head_count: 2,
            delta_key_size: 4,
            delta_value_size: 2,
            feed_forward_size: 12,
            expert_count: 4,
            experts_per_token: 2,
            expert_size: 8,
            expert_latent_size: 4,
            shared_expert_size: 8,
            ..Self::nano()
        }
    }

    /// Reads the decoder layout of a release's `params.json`. The vision encoder, the multi-token prediction layers,
    /// the quantization settings (including the `FP8` indexer and cache flags of `dsa` and the expert format), the
    /// checkpoint naming and conversion, parallelism and initialization settings, and `rope_theta`, which has no effect
    /// without positional encoding, are ignored here. Every other setting that changes the decoder computation must
    /// have the value that this implementation models, so that a release with a different computation fails here
    /// instead of producing different results. An absent optional setting counts as the modeled value.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigurationError::InvalidJson`] for malformed or missing required fields and
    /// [`ConfigurationError::Invalid`] for an unsupported feature or an inconsistent layout.
    pub fn from_json(json: &str) -> Result<Self, ConfigurationError> {
        let release: Release = serde_json::from_str(json)
            .map_err(|error| ConfigurationError::InvalidJson { message: error.to_string() })?;
        let invalid = |message: &str| ConfigurationError::Invalid { message: message.to_string() };

        let blocks = parse_pattern(&release.hybrid_layer_pattern)?;
        if release.n_layers != release.hybrid_layer_pattern.len() {
            return Err(invalid("`n_layers` disagrees with `hybrid_layer_pattern`"));
        }
        if release.tied_embeddings
            || release.nope != "nope"
            || release.yarn.is_some()
            || release.lerope
            || release.ffn_type != "squared_relu"
        {
            return Err(invalid(
                "expected untied embeddings, no positional encoding and squared rectified activations",
            ));
        }
        if !release.unemb_logits_in_fp32 || release.softmax_tanh_gating.is_some() {
            return Err(invalid("expected `f32` logits without a soft cap"));
        }

        let attention = &release.dsa;
        let latent =
            [&release.q_lora_rank, &release.kv_lora_rank, &release.qk_rope_head_dim, &release.qk_nope_head_dim];
        if release.n_kv_heads != 1
            || release.v_head_dim.is_some()
            || release.kv_sharing.is_some()
            || latent.iter().any(|size| size.is_some())
            || release.ragged_attention.is_some()
            || release.llama_4_scaling.is_some()
            || release.ssmax_scaling
            || attention.ssmax_scaling
            || attention.rope_head_dim != 0
            || attention.match_nope == Some(false)
        {
            return Err(invalid(
                "expected full-rank attention with one unshared key and value head of the query width, no rotary \
                 indexer dimensions and no ragged attention or softmax scaling",
            ));
        }
        if let Some(sharing) = &attention.sharing {
            let modes = sharing.split(',').collect::<Vec<_>>();
            let pattern = release.hybrid_layer_pattern.chars();
            if modes.len() != release.hybrid_layer_pattern.len()
                || pattern.zip(&modes).any(|(symbol, mode)| *mode != if symbol == '*' { "full" } else { "off" })
            {
                return Err(invalid("expected indexer sharing `full` at every attention sublayer and `off` elsewhere"));
            }
        }

        let experts = &release.moe;
        if experts.num_shared_experts != 1
            || experts.num_expert_groups != 1
            || experts.num_expert_groups_per_tok.is_some_and(|groups| groups != 1)
            || experts.use_load_balancing_bias == Some(false)
            || experts.route_every_n.is_some_and(|interval| interval != 1)
            || experts.first_k_dense_replace.is_some_and(|count| count != 0)
            || experts.renorm_strategy != "NORMALIZED_SIGMOID"
            || experts.router_bias_space != "score"
            || !experts.expert_latent_rms_norm
            || !experts.shortcut_moe_pos1
        {
            return Err(invalid(
                "expected one shared expert and normalized sigmoid routing with biases of latent shortcut experts at \
                 every expert sublayer",
            ));
        }

        let delta = &release.gdp;
        if delta.n_qk_heads != delta.n_v_heads
            || delta.output_gate != "mamba2"
            || delta.decay.activation != "softplus"
            || delta.decay.lower_bound.is_some()
        {
            return Err(invalid(
                "expected equal DeltaProduct head counts, a gated output and unbounded softplus decay",
            ));
        }

        let residual = &release.residual.wide_residual;
        if release.residual_in_fp32 || release.residual.residual_discount.is_some() || residual.wide_embedding {
            return Err(invalid("expected residual streams in the compute type without discount or wide embedding"));
        }

        let configuration = Self {
            compute_type: DataType::BF16,
            hidden_size: release.dim,
            vocabulary_size: release.vocab_size,
            maximum_sequence_length: release.max_position_embeddings,
            blocks,
            normalization_epsilon: release.norm_eps,
            residual_count: residual.num_residuals,
            maximum_forget: residual.retention.max_forget,
            head_count: release.n_heads,
            head_size: release.head_dim,
            indexer_head_count: attention.n_heads,
            indexer_head_size: attention.head_dim,
            indexer_top_k: attention.topk,
            indexer_epsilon: attention.norm_eps,
            delta_head_count: delta.n_qk_heads,
            delta_key_size: delta.qk_head_dim,
            delta_value_size: delta.v_head_dim,
            householder_count: delta.num_householder,
            convolution_width: delta.conv_kernel_size,
            feed_forward_size: release.hidden_dim,
            expert_count: experts.num_experts,
            experts_per_token: experts.num_experts_per_tok,
            route_scale: experts.routed_scale,
            expert_size: experts.expert_hidden_dim,
            expert_latent_size: experts.expert_latent_dim,
            shared_expert_size: experts.expert_hidden_dim,
            activation_clamp: release.squared_relu_tanh_clamp_scale,
        };

        let sizes = [
            configuration.hidden_size,
            configuration.vocabulary_size,
            configuration.maximum_sequence_length,
            configuration.residual_count,
            configuration.head_count,
            configuration.head_size,
            configuration.indexer_head_count,
            configuration.indexer_head_size,
            configuration.indexer_top_k,
            configuration.delta_head_count,
            configuration.delta_key_size,
            configuration.delta_value_size,
            configuration.householder_count,
            configuration.convolution_width,
            configuration.feed_forward_size,
            configuration.expert_count,
            configuration.expert_size,
            configuration.expert_latent_size,
        ];
        if sizes.contains(&0)
            || configuration.experts_per_token == 0
            || configuration.experts_per_token > configuration.expert_count
            || configuration.vocabulary_size > i32::MAX as usize
            || configuration.maximum_sequence_length > i32::MAX as usize
        {
            return Err(invalid("expected positive sizes and at most as many selected experts as experts"));
        }
        let scalars = [configuration.normalization_epsilon, configuration.indexer_epsilon, configuration.route_scale];
        if scalars.iter().any(|value| !value.is_finite() || *value <= 0.0)
            || !(0.0..=1.0).contains(&configuration.maximum_forget)
            || !configuration.activation_clamp.is_finite()
            || configuration.activation_clamp <= 0.0
        {
            return Err(invalid("expected positive epsilons, scales and clamp and a forget fraction in `[0, 1]`"));
        }

        Ok(configuration)
    }

    /// Sets the projection, residual and cache data type without changing the logical parameter layout.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigurationError::Invalid`] for types other than `F32` and `BF16`.
    pub fn with_compute_type(mut self, compute_type: DataType) -> Result<Self, ConfigurationError> {
        validate_compute_type(compute_type)?;
        self.compute_type = compute_type;
        Ok(self)
    }

    /// Returns the data type of projections, residual streams and cached keys and values.
    #[inline]
    pub fn compute_type(&self) -> DataType {
        self.compute_type
    }

    /// Returns the width of each residual stream.
    #[inline]
    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    /// Returns the number of token identifiers.
    #[inline]
    pub fn vocabulary_size(&self) -> usize {
        self.vocabulary_size
    }

    /// Returns the largest number of tokens in one document, which also bounds the cache capacity.
    #[inline]
    pub fn maximum_sequence_length(&self) -> usize {
        self.maximum_sequence_length
    }

    /// Returns the number of blocks.
    #[inline]
    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    /// Returns the sequence mixer of `block`.
    #[inline]
    pub(super) fn mixer_kind(&self, block: usize) -> Mistral5MixerKind {
        self.blocks[block].mixer
    }

    /// Returns the feed-forward branch of `block`, or [`None`] for a block without one.
    #[inline]
    pub(super) fn feed_forward_kind(&self, block: usize) -> Option<Mistral5FeedForwardKind> {
        self.blocks[block].feed_forward.map(|(kind, _)| kind)
    }

    /// Returns the sublayer index of the mixer of `block` in the layer pattern of the release, which prefixes the
    /// checkpoint names of all block weights except the dense feed-forward weights.
    #[inline]
    pub(super) fn sublayer(&self, block: usize) -> usize {
        self.blocks[block].sublayer
    }

    /// Returns the sublayer index that prefixes the checkpoint names of the feed-forward weights of `block`. Dense
    /// weights use their own sublayer and experts use the sublayer of their mixer.
    #[inline]
    pub(super) fn feed_forward_sublayer(&self, block: usize) -> Option<usize> {
        self.blocks[block].feed_forward.map(|(_, sublayer)| sublayer)
    }

    /// Returns the stabilizer of every root mean square normalization.
    #[inline]
    pub(super) fn normalization_epsilon(&self) -> f64 {
        self.normalization_epsilon
    }

    /// Returns the number of residual streams.
    #[inline]
    pub(super) fn residual_count(&self) -> usize {
        self.residual_count
    }

    /// Returns the largest fraction of a residual stream that a write can forget.
    #[inline]
    pub(super) fn maximum_forget(&self) -> f64 {
        self.maximum_forget
    }

    /// Returns the number of attention query heads.
    #[inline]
    pub(super) fn head_count(&self) -> usize {
        self.head_count
    }

    /// Returns the width of each attention head, including the single key and value head.
    #[inline]
    pub(super) fn head_size(&self) -> usize {
        self.head_size
    }

    /// Returns the number of indexer heads.
    #[inline]
    pub(super) fn indexer_head_count(&self) -> usize {
        self.indexer_head_count
    }

    /// Returns the width of each indexer head and of the shared indexer key.
    #[inline]
    pub(super) fn indexer_head_size(&self) -> usize {
        self.indexer_head_size
    }

    /// Returns the number of keys that the indexer selects for every query.
    #[inline]
    pub(super) fn indexer_top_k(&self) -> usize {
        self.indexer_top_k
    }

    /// Returns the stabilizer of the indexer layer normalizations.
    #[inline]
    pub(super) fn indexer_epsilon(&self) -> f64 {
        self.indexer_epsilon
    }

    /// Returns the number of DeltaProduct heads, which is shared by queries, keys and values.
    #[inline]
    pub(super) fn delta_head_count(&self) -> usize {
        self.delta_head_count
    }

    /// Returns the width of each DeltaProduct query and key head.
    #[inline]
    pub(super) fn delta_key_size(&self) -> usize {
        self.delta_key_size
    }

    /// Returns the width of each DeltaProduct value head.
    #[inline]
    pub(super) fn delta_value_size(&self) -> usize {
        self.delta_value_size
    }

    /// Returns the number of Householder updates that each token applies to a DeltaProduct state.
    #[inline]
    pub(super) fn householder_count(&self) -> usize {
        self.householder_count
    }

    /// Returns the number of taps of the short convolution of the DeltaProduct queries, keys and values.
    #[inline]
    pub(super) fn convolution_width(&self) -> usize {
        self.convolution_width
    }

    /// Returns the hidden width of the dense feed-forward networks.
    #[inline]
    pub(super) fn feed_forward_size(&self) -> usize {
        self.feed_forward_size
    }

    /// Returns the number of routed experts.
    #[inline]
    pub(super) fn expert_count(&self) -> usize {
        self.expert_count
    }

    /// Returns the number of routed experts that every token selects.
    #[inline]
    pub(super) fn experts_per_token(&self) -> usize {
        self.experts_per_token
    }

    /// Returns the sum of the routing weights of the selected experts of every token.
    #[inline]
    pub(super) fn route_scale(&self) -> f64 {
        self.route_scale
    }

    /// Returns the hidden width of each routed expert.
    #[inline]
    pub(super) fn expert_size(&self) -> usize {
        self.expert_size
    }

    /// Returns the width of the latent space in which the routed experts operate.
    #[inline]
    pub(super) fn expert_latent_size(&self) -> usize {
        self.expert_latent_size
    }

    /// Returns the hidden width of the shared expert.
    #[inline]
    pub(super) fn shared_expert_size(&self) -> usize {
        self.shared_expert_size
    }

    /// Returns the bound of the soft clamp applied before the squared rectified linear activation.
    #[inline]
    pub(super) fn activation_clamp(&self) -> f64 {
        self.activation_clamp
    }

    /// Returns the number of sparse attention blocks, which is also the number of key and value histories.
    pub(super) fn attention_count(&self) -> usize {
        self.blocks.iter().filter(|block| block.mixer == Mistral5MixerKind::SparseAttention).count()
    }

    /// Returns the number of DeltaProduct blocks.
    pub(super) fn delta_product_count(&self) -> usize {
        self.blocks.len() - self.attention_count()
    }

    /// Returns the number of channels of the short convolution of a DeltaProduct block, which concatenates its queries,
    /// its keys and its values.
    pub(super) fn convolution_channels(&self) -> usize {
        let steps = self.householder_count * (self.delta_key_size + self.delta_value_size);
        self.delta_head_count * (self.delta_key_size + steps)
    }
}

impl KeyValueCacheLayout for Mistral5Configuration {
    fn compute_type(&self) -> DataType {
        self.compute_type
    }

    fn maximum_sequence_length(&self) -> usize {
        self.maximum_sequence_length
    }

    fn history_count(&self) -> usize {
        self.attention_count()
    }

    fn history_window(&self, index: usize) -> Option<usize> {
        let _ = index;
        None
    }

    fn history_head_count(&self, index: usize) -> usize {
        let _ = index;
        1
    }

    fn history_head_size(&self, index: usize) -> usize {
        let _ = index;
        self.head_size
    }
}

/// Mixer and optional feed-forward branch of one block, with their sublayer indices.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct BlockLayout {
    /// Sequence mixer.
    mixer: Mistral5MixerKind,

    /// Sublayer index of the mixer.
    sublayer: usize,

    /// Feed-forward branch and the sublayer index of its checkpoint names, if any.
    feed_forward: Option<(Mistral5FeedForwardKind, usize)>,
}

/// Fields of a release's `params.json` that determine the decoder layout.
#[derive(Deserialize)]
struct Release {
    dim: usize,
    n_layers: usize,
    head_dim: usize,
    hidden_dim: usize,
    n_heads: usize,
    n_kv_heads: usize,
    norm_eps: f64,
    vocab_size: usize,
    tied_embeddings: bool,
    max_position_embeddings: usize,
    nope: String,
    yarn: Option<serde_json::Value>,
    #[serde(default)]
    lerope: bool,
    softmax_tanh_gating: Option<serde_json::Value>,
    v_head_dim: Option<serde_json::Value>,
    kv_sharing: Option<serde_json::Value>,
    q_lora_rank: Option<serde_json::Value>,
    kv_lora_rank: Option<serde_json::Value>,
    qk_rope_head_dim: Option<serde_json::Value>,
    qk_nope_head_dim: Option<serde_json::Value>,
    ragged_attention: Option<serde_json::Value>,
    llama_4_scaling: Option<serde_json::Value>,
    #[serde(default)]
    ssmax_scaling: bool,
    #[serde(default)]
    residual_in_fp32: bool,
    dsa: SparseAttention,
    moe: Experts,
    hybrid_layer_pattern: String,
    ffn_type: String,
    squared_relu_tanh_clamp_scale: f64,
    unemb_logits_in_fp32: bool,
    gdp: DeltaProduct,
    residual: Residual,
}

/// Sparse attention settings of a release.
#[derive(Deserialize)]
struct SparseAttention {
    topk: usize,
    n_heads: usize,
    head_dim: usize,
    rope_head_dim: usize,
    match_nope: Option<bool>,
    norm_eps: f64,
    #[serde(default)]
    ssmax_scaling: bool,
    sharing: Option<String>,
}

/// Expert settings of a release.
#[derive(Deserialize)]
struct Experts {
    num_experts: usize,
    num_experts_per_tok: usize,
    num_expert_groups: usize,
    num_expert_groups_per_tok: Option<usize>,
    use_load_balancing_bias: Option<bool>,
    route_every_n: Option<usize>,
    first_k_dense_replace: Option<usize>,
    routed_scale: f64,
    expert_hidden_dim: usize,
    num_shared_experts: usize,
    expert_latent_dim: usize,
    expert_latent_rms_norm: bool,
    shortcut_moe_pos1: bool,
    renorm_strategy: String,
    router_bias_space: String,
}

/// Gated DeltaProduct settings of a release.
#[derive(Deserialize)]
struct DeltaProduct {
    n_qk_heads: usize,
    n_v_heads: usize,
    qk_head_dim: usize,
    v_head_dim: usize,
    conv_kernel_size: usize,
    output_gate: String,
    decay: Decay,
    num_householder: usize,
}

/// DeltaProduct decay settings of a release.
#[derive(Deserialize)]
struct Decay {
    activation: String,
    lower_bound: Option<f64>,
}

/// Residual settings of a release.
#[derive(Deserialize)]
struct Residual {
    residual_discount: Option<serde_json::Value>,
    wide_residual: WideResidual,
}

/// Wide residual settings of a release.
#[derive(Deserialize)]
struct WideResidual {
    num_residuals: usize,
    #[serde(default)]
    wide_embedding: bool,
    retention: Retention,
}

/// Retention settings of the wide residual of a release.
#[derive(Deserialize)]
struct Retention {
    max_forget: f64,
}

/// Groups the sublayers of a layer `pattern` into blocks. Every mixer (`M` or `*`) starts a block and a following
/// feed-forward sublayer (`-` or `E`) joins it.
fn parse_pattern(pattern: &str) -> Result<Vec<BlockLayout>, ConfigurationError> {
    let mut blocks: Vec<BlockLayout> = Vec::new();
    for (sublayer, symbol) in pattern.chars().enumerate() {
        let feed_forward = match symbol {
            'M' | '*' => {
                let mixer =
                    if symbol == 'M' { Mistral5MixerKind::DeltaProduct } else { Mistral5MixerKind::SparseAttention };
                blocks.push(BlockLayout { mixer, sublayer, feed_forward: None });
                continue;
            }
            '-' => Mistral5FeedForwardKind::Dense,
            'E' => Mistral5FeedForwardKind::Experts,
            _ => {
                return Err(ConfigurationError::Invalid {
                    message: format!("unexpected sublayer `{symbol}` in the layer pattern"),
                });
            }
        };
        match blocks.last_mut() {
            Some(block) if block.feed_forward.is_none() => {
                let names = if feed_forward == Mistral5FeedForwardKind::Dense { sublayer } else { block.sublayer };
                block.feed_forward = Some((feed_forward, names));
            }
            _ => {
                return Err(ConfigurationError::Invalid {
                    message: format!("feed-forward sublayer {sublayer} does not follow a mixer"),
                });
            }
        }
    }
    if blocks.is_empty() {
        return Err(ConfigurationError::Invalid { message: "the layer pattern has no blocks".to_string() });
    }
    Ok(blocks)
}

#[cfg(test)]
pub(super) mod tests {
    use pretty_assertions::assert_eq;
    use serde_json::json;

    use super::*;

    /// Returns the reduced configuration with experts whose sizes fill whole `MXFP4` blocks.
    pub(in crate::mistral) fn packed_configuration() -> Mistral5Configuration {
        Mistral5Configuration { expert_latent_size: 32, expert_size: 64, ..Mistral5Configuration::reduced() }
    }

    /// Returns the `params.json` of Mistral 5 Nano, without the vision, multi-token prediction and quantization
    /// sections that the decoder ignores.
    fn nano_json() -> serde_json::Value {
        let sharing = NANO_PATTERN.chars().map(|symbol| if symbol == '*' { "full" } else { "off" }).collect::<Vec<_>>();
        let sharing = sharing.join(",");
        json!({
            "dim": 3072,
            "n_layers": 72,
            "head_dim": 256,
            "hidden_dim": 12288,
            "n_heads": 16,
            "n_kv_heads": 1,
            "rope_theta": 10000.0,
            "norm_eps": 1e-05,
            "vocab_size": 262144,
            "tied_embeddings": false,
            "max_position_embeddings": 1048576,
            "ragged_attention": null,
            "nope": "nope",
            "softmax_tanh_gating": null,
            "llama_4_scaling": null,
            "q_lora_rank": null,
            "qk_rope_head_dim": null,
            "qk_nope_head_dim": null,
            "kv_lora_rank": null,
            "v_head_dim": null,
            "ssmax_scaling": false,
            "lerope": false,
            "dsa": {
                "topk": 2048,
                "n_heads": 4,
                "head_dim": 128,
                "rope_head_dim": 0,
                "match_nope": true,
                "ssmax_scaling": false,
                "norm_eps": 1e-06,
                "sharing": sharing,
            },
            "yarn": null,
            "kv_sharing": null,
            "moe": {
                "route_every_n": 1,
                "first_k_dense_replace": 0,
                "num_experts": 512,
                "num_experts_per_tok": 10,
                "num_expert_groups": 1,
                "num_expert_groups_per_tok": 1,
                "routed_scale": 3.16,
                "expert_hidden_dim": 4096,
                "num_shared_experts": 1,
                "expert_latent_dim": 768,
                "expert_latent_rms_norm": true,
                "shortcut_moe_pos1": true,
                "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": true,
                "router_bias_space": "score",
            },
            "hybrid_layer_pattern": NANO_PATTERN,
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0,
            "unemb_logits_in_fp32": true,
            "gdp": {
                "n_qk_heads": 24,
                "n_v_heads": 24,
                "qk_head_dim": 128,
                "v_head_dim": 64,
                "conv_kernel_size": 4,
                "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": null},
                "num_householder": 3,
            },
            "residual": {
                "residual_discount": null,
                "wide_residual": {
                    "num_residuals": 3,
                    "wide_embedding": false,
                    "write_init_scale": 0.01,
                    "retention": {"init": 0.999, "max_forget": 0.1},
                },
            },
        })
    }

    #[test]
    fn test_mistral_5_configuration_nano() {
        let configuration = Mistral5Configuration::nano();
        assert_eq!(configuration.block_count(), 40);
        assert_eq!(configuration.attention_count(), 8);
        assert_eq!(configuration.delta_product_count(), 32);
        assert_eq!(configuration.convolution_channels(), 16_896);
        let kinds = (0..40).map(|block| configuration.feed_forward_kind(block)).collect::<Vec<_>>();
        assert_eq!(kinds.iter().filter(|kind| **kind == Some(Mistral5FeedForwardKind::Experts)).count(), 28);
        assert_eq!(kinds.iter().filter(|kind| **kind == Some(Mistral5FeedForwardKind::Dense)).count(), 4);
        assert_eq!(kinds.iter().filter(|kind| kind.is_none()).count(), 8);
    }

    #[test]
    fn test_mistral_5_configuration_reduced() {
        let configuration = Mistral5Configuration::reduced();
        assert_eq!(configuration.attention_count(), 1);
        assert_eq!(configuration.convolution_channels(), 2 * (4 + 3 * (4 + 2)));
    }

    #[test]
    fn test_mistral_5_configuration_from_json() {
        let json = nano_json();
        assert_eq!(Mistral5Configuration::from_json(&json.to_string()), Ok(Mistral5Configuration::nano()));

        assert!(matches!(
            Mistral5Configuration::from_json("{}"),
            Err(ConfigurationError::InvalidJson { message }) if message.starts_with("missing field `dim`"),
        ));

        // Layer patterns.
        let mut changed = json.clone();
        changed["hybrid_layer_pattern"] = json!("-M");
        assert!(matches!(
            Mistral5Configuration::from_json(&changed.to_string()),
            Err(ConfigurationError::Invalid { message })
                if message == "feed-forward sublayer 0 does not follow a mixer",
        ));
        changed["hybrid_layer_pattern"] = json!("M-X");
        assert!(matches!(
            Mistral5Configuration::from_json(&changed.to_string()),
            Err(ConfigurationError::Invalid { message }) if message == "unexpected sublayer `X` in the layer pattern",
        ));
        changed["hybrid_layer_pattern"] = json!("");
        assert!(matches!(
            Mistral5Configuration::from_json(&changed.to_string()),
            Err(ConfigurationError::Invalid { message }) if message == "the layer pattern has no blocks",
        ));

        let mut changed = json.clone();
        changed["n_layers"] = json!(71);
        assert!(matches!(
            Mistral5Configuration::from_json(&changed.to_string()),
            Err(ConfigurationError::Invalid { message })
                if message == "`n_layers` disagrees with `hybrid_layer_pattern`",
        ));

        let embeddings = "expected untied embeddings, no positional encoding and squared rectified activations";
        for (field, value) in
            [("tied_embeddings", json!(true)), ("yarn", json!({"factor": 4.0})), ("lerope", json!(true))]
        {
            let mut changed = json.clone();
            changed[field] = value;
            assert!(matches!(
                Mistral5Configuration::from_json(&changed.to_string()),
                Err(ConfigurationError::Invalid { message }) if message == embeddings,
            ));
        }

        let mut changed = json.clone();
        changed["softmax_tanh_gating"] = json!(30.0);
        assert!(matches!(
            Mistral5Configuration::from_json(&changed.to_string()),
            Err(ConfigurationError::Invalid { message }) if message == "expected `f32` logits without a soft cap",
        ));

        // Attention settings.
        let attention = "expected full-rank attention with one unshared key and value head of the query width, no \
                         rotary indexer dimensions and no ragged attention or softmax scaling";
        for (field, value) in [
            ("n_kv_heads", json!(2)),
            ("v_head_dim", json!(128)),
            ("kv_sharing", json!({})),
            ("q_lora_rank", json!(1536)),
            ("kv_lora_rank", json!(512)),
            ("qk_rope_head_dim", json!(64)),
            ("qk_nope_head_dim", json!(128)),
            ("ragged_attention", json!({})),
            ("llama_4_scaling", json!({})),
            ("ssmax_scaling", json!(true)),
        ] {
            let mut changed = json.clone();
            changed[field] = value;
            assert!(matches!(
                Mistral5Configuration::from_json(&changed.to_string()),
                Err(ConfigurationError::Invalid { message }) if message == attention,
            ));
        }
        for (field, value) in [("ssmax_scaling", json!(true)), ("match_nope", json!(false))] {
            let mut changed = json.clone();
            changed["dsa"][field] = value;
            assert!(matches!(
                Mistral5Configuration::from_json(&changed.to_string()),
                Err(ConfigurationError::Invalid { message }) if message == attention,
            ));
        }

        let mut changed = json.clone();
        changed["dsa"]["sharing"] = json!(changed["dsa"]["sharing"].as_str().unwrap().replacen("full", "shared", 1));
        assert!(matches!(
            Mistral5Configuration::from_json(&changed.to_string()),
            Err(ConfigurationError::Invalid { message })
                if message == "expected indexer sharing `full` at every attention sublayer and `off` elsewhere",
        ));

        // Expert settings.
        let experts = "expected one shared expert and normalized sigmoid routing with biases of latent shortcut \
                       experts at every expert sublayer";
        for (field, value) in [
            ("router_bias_space", json!("logit")),
            ("use_load_balancing_bias", json!(false)),
            ("num_expert_groups_per_tok", json!(2)),
            ("route_every_n", json!(2)),
            ("first_k_dense_replace", json!(1)),
        ] {
            let mut changed = json.clone();
            changed["moe"][field] = value;
            assert!(matches!(
                Mistral5Configuration::from_json(&changed.to_string()),
                Err(ConfigurationError::Invalid { message }) if message == experts,
            ));
        }

        let mut changed = json.clone();
        changed["gdp"]["decay"]["lower_bound"] = json!(-5.0);
        assert!(matches!(
            Mistral5Configuration::from_json(&changed.to_string()),
            Err(ConfigurationError::Invalid { message })
                if message == "expected equal DeltaProduct head counts, a gated output and unbounded softplus decay",
        ));

        let mut changed = json.clone();
        changed["moe"]["num_experts_per_tok"] = json!(513);
        assert!(matches!(
            Mistral5Configuration::from_json(&changed.to_string()),
            Err(ConfigurationError::Invalid { message })
                if message == "expected positive sizes and at most as many selected experts as experts",
        ));

        // Residual settings.
        let residual = "expected residual streams in the compute type without discount or wide embedding";
        let mut changed = json.clone();
        changed["residual_in_fp32"] = json!(true);
        assert!(matches!(
            Mistral5Configuration::from_json(&changed.to_string()),
            Err(ConfigurationError::Invalid { message }) if message == residual,
        ));
        let mut changed = json.clone();
        changed["residual"]["residual_discount"] = json!(0.5);
        assert!(matches!(
            Mistral5Configuration::from_json(&changed.to_string()),
            Err(ConfigurationError::Invalid { message }) if message == residual,
        ));
        let mut changed = json.clone();
        changed["residual"]["wide_residual"]["wide_embedding"] = json!(true);
        assert!(matches!(
            Mistral5Configuration::from_json(&changed.to_string()),
            Err(ConfigurationError::Invalid { message }) if message == residual,
        ));

        let mut changed = json;
        changed["residual"]["wide_residual"]["retention"]["max_forget"] = json!(1.5);
        assert!(matches!(
            Mistral5Configuration::from_json(&changed.to_string()),
            Err(ConfigurationError::Invalid { message })
                if message == "expected positive epsilons, scales and clamp and a forget fraction in `[0, 1]`",
        ));
    }

    #[test]
    fn test_mistral_5_configuration_with_compute_type() {
        let configuration = Mistral5Configuration::reduced().with_compute_type(DataType::BF16).unwrap();
        assert_eq!(configuration.compute_type(), DataType::BF16);
        assert!(matches!(
            Mistral5Configuration::reduced().with_compute_type(DataType::F16),
            Err(ConfigurationError::Invalid { message })
                if message == "expected `f32` or `bf16` computation but got `f16`",
        ));
    }

    #[test]
    fn test_mistral_5_configuration_compute_type() {
        assert_eq!(Mistral5Configuration::nano().compute_type(), DataType::BF16);
    }

    #[test]
    fn test_mistral_5_configuration_hidden_size() {
        assert_eq!(Mistral5Configuration::nano().hidden_size(), 3072);
    }

    #[test]
    fn test_mistral_5_configuration_vocabulary_size() {
        assert_eq!(Mistral5Configuration::nano().vocabulary_size(), 262_144);
    }

    #[test]
    fn test_mistral_5_configuration_maximum_sequence_length() {
        assert_eq!(Mistral5Configuration::nano().maximum_sequence_length(), 1_048_576);
    }

    #[test]
    fn test_mistral_5_configuration_block_count() {
        assert_eq!(Mistral5Configuration::reduced().block_count(), 4);
    }

    #[test]
    fn test_mistral_5_configuration_mixer_kind() {
        let configuration = Mistral5Configuration::nano();
        assert_eq!(configuration.mixer_kind(2), Mistral5MixerKind::DeltaProduct);
        assert_eq!(configuration.mixer_kind(3), Mistral5MixerKind::SparseAttention);
        assert_eq!(configuration.mixer_kind(36), Mistral5MixerKind::SparseAttention);
    }

    #[test]
    fn test_mistral_5_configuration_feed_forward_kind() {
        let configuration = Mistral5Configuration::nano();
        assert_eq!(configuration.feed_forward_kind(0), Some(Mistral5FeedForwardKind::Dense));
        assert_eq!(configuration.feed_forward_kind(2), None);
        assert_eq!(configuration.feed_forward_kind(3), Some(Mistral5FeedForwardKind::Experts));
        assert_eq!(configuration.feed_forward_kind(39), Some(Mistral5FeedForwardKind::Dense));
    }

    #[test]
    fn test_mistral_5_configuration_sublayer() {
        let configuration = Mistral5Configuration::nano();
        let sublayers = (0..40).map(|block| configuration.sublayer(block)).collect::<Vec<_>>();
        assert_eq!(&sublayers[..8], [0, 2, 4, 5, 7, 9, 11, 12]);
        assert_eq!(&sublayers[35..], [63, 64, 66, 68, 70]);
        assert_eq!(configuration.feed_forward_sublayer(0), Some(1));
        assert_eq!(configuration.feed_forward_sublayer(3), Some(5));
        assert_eq!(configuration.feed_forward_sublayer(39), Some(71));
    }
}
