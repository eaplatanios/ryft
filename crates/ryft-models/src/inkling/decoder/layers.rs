//! Residual reads, loop gates, routed experts and the composition of one physical Inkling 2 layer.

use ryft_checkpoints::ArraySpecification;
use ryft_checkpoints::codecs::{MXFP8_BLOCK_SIZE, NVFP4_BLOCK_SIZE};
use ryft_core::{
    Add, ArrayMemberType, ArrayOperations, ArrayType, DataType, Div, Mul, Parameter, ProgramError, ReductionKind,
    SortDirection, Sub, TopK,
};
use ryft_macros::Parameterized as ParameterizedDerive;

use crate::experts::{dense_weights, selected_scores};
use crate::inkling::configuration::Inkling2Configuration;
use crate::inkling::decoder::attention::{Inkling2Attention, Inkling2Convolution};
use crate::inkling::decoder::{Inkling2LoopMessages, Inkling2Masks, Inkling2Model, Inkling2State, Inkling2Step};
use crate::layers::{linear, rms_norm, scale, softcap, static_shape};
use crate::{DecoderOperations, ExpertProjection, ExpertProjector};

/// Routed experts of one Inkling 2 layer, which route every token to [`Inkling2Configuration::experts_per_token`]
/// experts and sum their outputs.
///
/// The routing score of an expert is the sigmoid of its router logit, computed in `f32`. The experts with the largest
/// sums of score and router bias are selected, with ties going to the expert with the smaller index, and the routing
/// weights of the selected experts are their scores (without the bias) normalized to sum to
/// [`Inkling2Configuration::route_scale`]. When all selected scores underflow to zero, they receive equal weights.
///
/// An expert computes its gate branch `g` and its up branch `u` with its first projection and then applies its
/// second projection to `weight · softcap(g) · sigmoid(g) · softcap(u)`, where the
/// product is computed in `f32` and rounded to the compute data type. The outputs of the selected experts are summed in
/// `f32`. Both projections are computed by the [`ExpertProjector`] of the caller, which determines their numerical
/// precision.
#[derive(Clone, Debug, PartialEq, Eq, Hash, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
pub struct Inkling2Experts<P: Parameter> {
    /// Router projection of shape `[experts, hidden]`.
    router: P,

    /// Per expert bias of shape `[experts]` that is added to the routing scores only when selecting experts. It is
    /// selection metadata rather than a trained weight, because the selection has no gradient.
    router_bias: P,

    /// Gate and up weights, logically `[experts, 2 · expert_size, hidden]`. Even rows produce the gate and odd rows
    /// produce the up branch. Both projections store two elements per byte along the last axis for `NVFP4`.
    gate_up: P,

    /// Block scales for the gate and up weights when the projection is quantized.
    gate_up_scales: Option<P>,

    /// One `NVFP4` outer scale per expert, shared by its gate and up rows.
    gate_up_outer_scale: Option<P>,

    /// Down weights, logically `[experts, hidden, expert_size]`.
    down: P,

    /// Block scales for the down weights when the projection is quantized.
    down_scales: Option<P>,

    /// One `NVFP4` outer scale per expert for its down weights.
    down_outer_scale: Option<P>,
}

impl Inkling2Experts<ArraySpecification> {
    /// Returns the specification of the experts of `layer`.
    fn specification(configuration: &Inkling2Configuration, layer: usize) -> Self {
        let prefix = format!("model.llm.layers.{layer}.mlp");
        let hidden = configuration.hidden_size();
        let experts = configuration.expert_count();
        let expert_size = configuration.expert_size();
        let array = |name: &str, shape: &[usize]| {
            ArraySpecification::new(format!("{prefix}.{name}"), ArrayType::new_static(DataType::F32, shape.to_vec()))
        };
        Self {
            router: array("gate.weight", &[experts, hidden]),
            router_bias: array("gate.bias", &[experts]),
            gate_up: array("experts.w13_weight", &[experts, 2 * expert_size, hidden]),
            gate_up_scales: None,
            gate_up_outer_scale: None,
            down: array("experts.w2_weight", &[experts, hidden, expert_size]),
            down_scales: None,
            down_outer_scale: None,
        }
    }
}

impl<V: ArrayOperations + TopK> Inkling2Experts<V>
where
    V::Type: ArrayMemberType,
{
    /// Routes each token to its selected experts. When requested, diagnostics include the normalized routing
    /// weights of shape `[batch · sequence, experts]`, including zeros for unselected experts.
    fn forward<X: ExpertProjector<V>>(
        &self,
        configuration: &Inkling2Configuration,
        projector: &X,
        (visit, layer): (usize, usize),
        input: &V,
        active: &V,
        diagnostics: bool,
    ) -> Result<(V, Option<V>), ProgramError> {
        let compute_type = configuration.compute_type();
        let experts = configuration.expert_count();
        let selected = configuration.experts_per_token();
        let expert_size = configuration.expert_size();
        let shape = static_shape(input)?;
        let (batch, length, hidden) = (shape[0], shape[1], shape[2]);
        let tokens = batch * length;
        let input = input.reshape([tokens, hidden])?;

        // Only the unbiased scores of the selected experts carry gradients. Sum them in expert order so that
        // compact routing agrees with the dense reference even when the router bias changes their ranking.
        let router = self.router.convert_element_type(compute_type)?;
        let logits = linear(&input, &router, DataType::F32, DataType::F32)?;
        let scores = logits.logistic()?;
        let (_, indices) = Add::add(&scores, &self.router_bias.reshape([1, experts])?)?.top_k(selected, 1)?;
        let indices = V::sort(&[indices], 1, SortDirection::Ascending)?.remove(0);
        let logits = selected_scores(&logits, &indices)?;
        let scores = logits.logistic()?;
        let total = scores.reduce(&[1], ReductionKind::Sum)?.reshape([tokens, 1])?;

        // Differentiating the quotient can underflow its squared denominator or overflow the gradient
        // with respect to a tiny score. In this range sigmoid(x) rounds to exp(x), so use softmax directly
        // on the logits. If every score underflowed, equal logits give the uniform fallback.
        let tiny = total.less_than(&total.fill_like(f32::MIN_POSITIVE.sqrt())?)?;
        let denominator = tiny.select(&total.one_like()?, &total)?;
        let logits = total.equal(&total.zero_like()?)?.select(&logits.zero_like()?, &logits)?;
        let weights = tiny.select(&logits.softmax(1)?, &Div::div(&scores, &denominator)?)?;
        let routing = scale(&weights, configuration.route_scale())?;

        let weights = diagnostics
            .then(|| {
                let routing = active.select(&routing, &routing.zero_like()?)?;
                dense_weights(&indices, &routing, experts)
            })
            .transpose()?;

        // The checkpoint interleaves gate and up channels. Apply routing before rounding the activation and
        // quantizing it for the down projection. Moving this multiplication after the projection changes the result.
        let activate = |gate_up: &V, routing: &V| {
            let gate = gate_up.slice_axis(1, 0, 2 * expert_size, 2)?.convert_element_type(DataType::F32)?;
            let up = gate_up.slice_axis(1, 1, 2 * expert_size, 2)?.convert_element_type(DataType::F32)?;
            let activation = Mul::mul(
                &Mul::mul(&softcap(&gate, configuration.gate_softcap())?, &gate.logistic()?)?,
                &softcap(&up, configuration.up_softcap())?,
            )?;
            Mul::mul(&activation, routing)?.convert_element_type(compute_type)
        };

        let input = input.convert_element_type(compute_type)?;
        let projections = match (&self.gate_up_scales, &self.down_scales) {
            (None, None) => [ExpertProjection::Floating(&self.gate_up), ExpertProjection::Floating(&self.down)],
            (Some(gate_up), Some(down)) => [
                ExpertProjection::Quantized {
                    elements: &self.gate_up,
                    scales: gate_up,
                    global_scale: self.gate_up_outer_scale.as_ref(),
                },
                ExpertProjection::Quantized {
                    elements: &self.down,
                    scales: down,
                    global_scale: self.down_outer_scale.as_ref(),
                },
            ],
            _ => {
                return Err(ProgramError::InvalidArgument {
                    message: format!("incomplete expert scales in layer {layer}"),
                });
            }
        };
        let output = projector.project_routed(
            (visit, layer),
            &input,
            &indices,
            &routing,
            Some(active),
            projections,
            &activate,
        )?;
        Ok((output.reshape([batch, length, hidden])?, weights))
    }
}

/// Low rank gate that merges a message of the previous pass of the loop into an input of a core layer. For an input
/// `x` and a message `m`, the gate normalizes both by their root mean square, projects their concatenation to
/// [`Inkling2LoopConfiguration::gate_rank`](crate::inkling::Inkling2LoopConfiguration::gate_rank) dimensions, and
/// produces two bounded gates from that, a forget gate `f` and a gain `g`. The result is `(1 − f) · x + g · m`, so a
/// gate whose projections are zero passes its input through unchanged.
#[derive(Clone, Debug, PartialEq, Eq, Hash, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
pub struct Inkling2LoopGate<P: Parameter> {
    /// Projection of shape `[gate_rank, 2 · hidden]` of the concatenated normalized input and message.
    down: P,

    /// Projection of shape `[hidden, gate_rank]` that produces the gain of the message.
    gain: P,

    /// Projection of shape `[hidden, gate_rank]` that produces the forget gate of the input.
    forget: P,
}

impl Inkling2LoopGate<ArraySpecification> {
    /// Returns the specification of the loop gate named `name` of `layer`.
    fn specification(configuration: &Inkling2Configuration, layer: usize, name: &str, gate_rank: usize) -> Self {
        let prefix = format!("model.llm.layers.{layer}.controllers.{name}");
        let hidden = configuration.hidden_size();
        let array = |name: &str, shape: [usize; 2]| {
            ArraySpecification::new(format!("{prefix}.{name}"), ArrayType::new_static(DataType::F32, shape))
        };
        Self {
            down: array("down_weight", [gate_rank, 2 * hidden]),
            gain: array("gain_weight", [hidden, gate_rank]),
            forget: array("forget_weight", [hidden, gate_rank]),
        }
    }
}

impl<V: ArrayOperations> Inkling2LoopGate<V>
where
    V::Type: ArrayMemberType,
{
    /// Merges `message` into `input`, both of shape `[batch, sequence, hidden]`, and returns an `f32` array of that
    /// shape. The projection to the gate rank is computed at the compute data type and the rest in `f32`.
    fn forward(&self, configuration: &Inkling2Configuration, input: &V, message: &V) -> Result<V, ProgramError> {
        let compute_type = configuration.compute_type();
        let epsilon = configuration.normalization_epsilon();
        let rounded = |value: &V| value.convert_element_type(compute_type)?.convert_element_type(DataType::F32);
        let joined = rms_norm(input, None, epsilon)?.concatenate_with([&rms_norm(message, None, epsilon)?], 2)?;
        let hidden = linear(&joined, &self.down, compute_type, compute_type)?.convert_element_type(DataType::F32)?;
        let gain = linear(&hidden, &rounded(&self.gain)?, DataType::F32, DataType::F32)?.tanh()?;
        let forget = linear(&hidden, &rounded(&self.forget)?, DataType::F32, DataType::F32)?.tanh()?;
        let input = input.convert_element_type(DataType::F32)?;
        let message = message.convert_element_type(DataType::F32)?;
        Add::add(&Sub::sub(&input, &Mul::mul(&forget, &input)?)?, &Mul::mul(&gain, &message)?)
    }
}

/// Loop gates of one core layer, one for each of its four inputs.
#[derive(Clone, Debug, PartialEq, Eq, Hash, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
pub struct Inkling2LoopGates<P: Parameter> {
    /// Gate of the input from which queries are projected.
    query: Inkling2LoopGate<P>,

    /// Gate of the input from which keys are projected.
    key: Inkling2LoopGate<P>,

    /// Gate of the input from which values are projected.
    value: Inkling2LoopGate<P>,

    /// Gate of the input of the experts.
    experts: Inkling2LoopGate<P>,
}

/// One physical layer of the Inkling 2 decoder, which consists of attention followed by routed experts, each
/// followed by a short convolution, together with the queries and normalization gains of their inputs.
#[derive(Clone, Debug, PartialEq, Eq, Hash, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
pub struct Inkling2Layer<P: Parameter> {
    /// Queries of the residual reads that produce the attention inputs. A local layer has one query of shape
    /// `[hidden]` that is shared by its queries, keys, and values, and a global layer has three of shape
    /// `[3, hidden]`. The first layer of the decoder has none, because it reads the embeddings directly.
    attention_queries: Option<P>,

    /// Normalization gains of the attention inputs, each of shape `[hidden]`. A local layer has one that is shared
    /// by its queries, keys, and values, and a global layer has three.
    attention_norms: Vec<P>,

    /// Attention of this layer.
    attention: Inkling2Attention<P>,

    /// Short convolution of the attention output.
    attention_convolution: Inkling2Convolution<P>,

    /// Query of shape `[hidden]` of the residual read that produces the input of the experts.
    experts_query: P,

    /// Normalization gain of shape `[hidden]` of the input of the experts.
    experts_norm: P,

    /// Routed experts of this layer.
    experts: Inkling2Experts<P>,

    /// Short convolution of the output of the experts.
    experts_convolution: Inkling2Convolution<P>,

    /// Loop gates of this layer, which only core layers have.
    loop_gates: Option<Inkling2LoopGates<P>>,
}

impl Inkling2Layer<ArraySpecification> {
    /// Returns the specification of `layer`.
    pub(super) fn specification(configuration: &Inkling2Configuration, layer: usize) -> Self {
        let hidden = configuration.hidden_size();
        let local = configuration.is_local_layer(layer);
        let vector = |name: String| ArraySpecification::new(name, ArrayType::new_static(DataType::F32, [hidden]));
        let prefix = format!("model.llm.layers.{layer}");
        let attention_queries = (layer > 0).then(|| {
            let shape = if local { vec![hidden] } else { vec![3, hidden] };
            ArraySpecification::new(
                format!("model.llm.attn_res.attn_queries.{}", layer - 1),
                ArrayType::new_static(DataType::F32, shape),
            )
        });
        let attention_norms = if local {
            vec![vector(format!("{prefix}.attn_norm.weight"))]
        } else {
            ["q_input_norm", "k_input_norm", "v_input_norm"]
                .map(|name| vector(format!("{prefix}.{name}.weight")))
                .into_iter()
                .collect()
        };
        let loop_gates = configuration.r#loop().filter(|_| configuration.is_core_layer(layer)).map(|r#loop| {
            let gate = |name: &str| Inkling2LoopGate::specification(configuration, layer, name, r#loop.gate_rank());
            Inkling2LoopGates { query: gate("attn"), key: gate("k"), value: gate("v"), experts: gate("mlp") }
        });
        Self {
            attention_queries,
            attention_norms,
            attention: Inkling2Attention::specification(configuration, layer),
            attention_convolution: Inkling2Convolution::static_specification(
                configuration,
                format!("{prefix}.attn_sconv.weight"),
                hidden,
            ),
            experts_query: vector(format!("model.llm.attn_res.mlp_queries.{layer}")),
            experts_norm: vector(format!("{prefix}.mlp_norm.weight")),
            experts: Inkling2Experts::specification(configuration, layer),
            experts_convolution: Inkling2Convolution::static_specification(
                configuration,
                format!("{prefix}.mlp_sconv.weight"),
                hidden,
            ),
            loop_gates,
        }
    }

    /// Returns the two routed expert projections in checkpoint order.
    pub(super) fn expert_projections(&self) -> [&ArraySpecification; 2] {
        [&self.experts.gate_up, &self.experts.down]
    }

    /// Replaces the floating expert specifications with packed weights and their scales.
    pub(super) fn quantize_experts(&mut self, nvfp4: bool) -> Result<(), ProgramError> {
        let (element_type, scale_type, block_size) = if nvfp4 {
            (DataType::U8, DataType::F8E4M3FN, NVFP4_BLOCK_SIZE)
        } else {
            (DataType::F8E4M3FN, DataType::F8E8M0FNU, MXFP8_BLOCK_SIZE)
        };
        let experts = &mut self.experts;
        for (weights, scales, outer) in [
            (&mut experts.gate_up, &mut experts.gate_up_scales, &mut experts.gate_up_outer_scale),
            (&mut experts.down, &mut experts.down_scales, &mut experts.down_outer_scale),
        ] {
            let shape = weights.r#type().static_shape().unwrap();
            let &[count, outputs, inputs] = shape.dimensions() else { unreachable!() };
            let name = weights.name();
            if !inputs.is_multiple_of(block_size) {
                return Err(ProgramError::InvalidArgument {
                    message: format!("projection `{name}` has {inputs} inputs but requires blocks of {block_size}"),
                });
            }

            *scales = Some(ArraySpecification::new(
                format!("{name}_scale"),
                ArrayType::new_static(scale_type, [count, outputs, inputs / block_size]),
            ));
            if nvfp4 {
                *outer = Some(ArraySpecification::new(
                    format!("{name}_amax"),
                    ArrayType::new_static(DataType::F32, [count, 1, 1]),
                ));
            }
            let width = if nvfp4 { inputs / 2 } else { inputs };
            *weights = ArraySpecification::new(name, ArrayType::new_static(element_type, [count, outputs, width]));
        }
        Ok(())
    }
}

impl<P: Parameter> Inkling2Layer<P> {
    /// Returns whether this layer expects packed expert weights.
    pub(super) fn is_quantized(&self) -> bool {
        self.experts.gate_up_scales.is_some()
    }
}

impl<V: DecoderOperations> Inkling2Layer<V>
where
    V::Type: ArrayMemberType,
{
    /// Applies this layer to the block states of the decoder and returns the routing weights of its experts.
    ///
    /// # Parameters
    ///
    ///   - `model`: Bound decoder and expert projection policy.
    ///   - `masks`: Masks of the inputs of the decoder.
    ///   - `(visit, layer)`: Position in the execution schedule and physical layer index.
    ///   - `state`: Block states of the decoder, which this function advances.
    ///   - `messages`: Messages from the previous pass of the loop, for the applications of a core layer after the
    ///     first pass.
    ///   - `step`: The active cache and its update policy during extension.
    ///   - `diagnostics`: Whether to materialize the dense routing weights.
    pub(super) fn forward<X: ExpertProjector<V>>(
        &self,
        model: &Inkling2Model<'_, V, X>,
        masks: &Inkling2Masks<V>,
        (visit, layer): (usize, usize),
        state: &mut Inkling2State<V>,
        messages: Option<&Inkling2LoopMessages<V>>,
        mut step: Option<&mut Inkling2Step<'_, '_, V>>,
        diagnostics: bool,
    ) -> Result<Option<V>, ProgramError> {
        let configuration = model.configuration;
        let projector = &model.projector;
        let compute_type = configuration.compute_type();
        let epsilon = configuration.normalization_epsilon();
        let local = configuration.is_local_layer(layer);
        let rounded = |value: &V| value.convert_element_type(compute_type)?.convert_element_type(DataType::F32);

        // A local layer reads one input that its queries, keys, and values share, and a global layer reads three.
        let mut inputs = match &self.attention_queries {
            None => vec![state.current.clone()],
            Some(queries) if local => vec![state.read(configuration, queries)?],
            Some(queries) => (0..3)
                .map(|index| state.read(configuration, &queries.index_axis(0, index, false)?))
                .collect::<Result<Vec<_>, _>>()?,
        };
        if let (Some(messages), Some(gates)) = (messages, &self.loop_gates) {
            let input = |index: usize| &inputs[index.min(inputs.len() - 1)];
            inputs = vec![
                gates.query.forward(configuration, input(0), &messages.query)?,
                gates.key.forward(configuration, input(1), &messages.key)?,
                gates.value.forward(configuration, input(2), &messages.value)?,
            ];
        }
        let inputs = inputs
            .iter()
            .enumerate()
            .map(|(index, input)| {
                let gain = rounded(&self.attention_norms[index.min(self.attention_norms.len() - 1)])?;
                rms_norm(input, Some(&gain), epsilon)?.convert_element_type(compute_type)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let input = |index: usize| &inputs[index.min(inputs.len() - 1)];
        let attention =
            self.attention
                .forward(configuration, masks, local, [input(0), input(1), input(2)], step.as_deref_mut())?;
        let attention = self.attention_convolution.forward(
            configuration,
            masks,
            &attention,
            None,
            1,
            step.as_deref_mut().map(|step| &mut step.cache.visits[step.visit].attention_history),
        )?;

        // The first layer of a block completes the previous block and restarts the running state.
        let attention = attention.convert_element_type(DataType::F32)?;
        let current = if layer.is_multiple_of(configuration.block_layer_count()) {
            state.completed.push(state.current.clone());
            attention
        } else {
            Add::add(&state.current.convert_element_type(DataType::F32)?, &attention)?
        };
        state.current = current.clone();

        let experts_input = state.read(configuration, &self.experts_query)?;
        let experts_input = match (messages, &self.loop_gates) {
            (Some(messages), Some(gates)) => gates.experts.forward(configuration, &experts_input, &messages.experts)?,
            _ => experts_input,
        };
        let experts_input = rms_norm(&experts_input, Some(&rounded(&self.experts_norm)?), epsilon)?
            .convert_element_type(compute_type)?;
        let (experts, routing_weights) = self.experts.forward(
            configuration,
            projector,
            (visit, layer),
            &experts_input,
            &masks.active,
            diagnostics,
        )?;
        let experts = self.experts_convolution.forward(
            configuration,
            masks,
            &experts,
            None,
            1,
            step.map(|step| &mut step.cache.visits[step.visit].experts_history),
        )?;
        state.current =
            Add::add(&current, &experts.convert_element_type(DataType::F32)?)?.convert_element_type(compute_type)?;
        Ok(routing_weights)
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{Array, ConvertElementType, FillLike, Reshape, Slice, ZeroLike, differentiate_at};

    use crate::FloatingExpertProjector;
    use crate::inkling::decoder::Inkling2Decoder;
    use crate::inkling::tests::{test_configuration, test_decoder};

    use super::*;

    impl Inkling2Layer<Array> {
        pub(in crate::inkling::decoder) fn round_experts(&mut self, compute_type: DataType) {
            self.experts.gate_up = self.experts.gate_up.convert_element_type(compute_type).unwrap();
            self.experts.down = self.experts.down.convert_element_type(compute_type).unwrap();
        }

        pub(in crate::inkling::decoder) fn fix_routes(&mut self) {
            self.experts.router = self.experts.router.zero_like().unwrap();
            self.experts.router_bias = Array::vector(vec![0.0f32, 1.0, 1.0, 2.0]).unwrap();
        }
    }

    #[test]
    fn test_inkling_2_experts_forward() {
        // Every sigmoid underflows to zero. Bias still selects the two experts that share the route scale.
        let configuration = test_configuration();
        let projector = FloatingExpertProjector::new(DataType::F32);
        let mut decoder = test_decoder(&configuration);
        let experts = &mut decoder.layers[0].experts;
        experts.router = experts.router.fill_like(-100.0f32).unwrap();
        experts.router_bias = Array::vector(vec![0.0f32, 1.0, 0.0, 2.0]).unwrap();
        let input = Array::from_elements(ArrayType::new_static(DataType::F32, [1, 1, 32]), &[1.0f32; 32]).unwrap();
        let active = Array::matrix(1, 1, vec![true]).unwrap();
        let (output, routing) = experts.forward(&configuration, &projector, (0, 0), &input, &active, true).unwrap();
        assert_eq!(routing, Some(Array::matrix(1, 4, vec![0.0f32, 4.0, 0.0, 4.0]).unwrap()));
        assert!(output.elements::<f32>().unwrap().iter().all(|value| value.is_finite()));
    }

    #[test]
    fn test_inkling_2_experts_forward_tiny_routing_scores() {
        // Both selected logits are -88. Their sigmoid scores are positive, but the square of their sum
        // underflows in f32. Each route has weight 4 with derivatives +2 and -2 for the two logits.
        let configuration = test_configuration();
        let projector = FloatingExpertProjector::new(DataType::F32);
        let mut decoder = test_decoder(&configuration);
        let experts = &mut decoder.layers[0].experts;
        experts.router = experts.router.fill_like(-88.0f32 / 32.0).unwrap();
        experts.router_bias = Array::vector(vec![0.0f32, 1.0, 0.0, 2.0]).unwrap();
        let input = Array::from_elements(ArrayType::new_static(DataType::F32, [1, 1, 32]), &[1.0f32; 32]).unwrap();
        let active = Array::matrix(1, 1, vec![true]).unwrap();
        let (weight, gradients) = differentiate_at(experts.clone())
            .with_captures((input, active))
            .value_and_gradient(|experts, (input, active)| {
                let (_, routing) = experts.forward(&configuration, &projector, (0, 0), &input, &active, true)?;
                routing.unwrap().slice_axis(1, 1, 2, 1)?.reshape([])
            })
            .unwrap();
        assert_eq!(weight.elements::<f32>().unwrap(), vec![4.0]);
        let gradients = gradients.router.elements::<f32>().unwrap();
        for (actual, expected) in gradients.iter().step_by(32).zip([0.0, 2.0, 0.0, -2.0]) {
            assert!((actual - expected).abs() < 1e-6, "expected {expected}, got {actual}");
        }
    }

    #[test]
    fn test_inkling_2_layer_quantize_experts() {
        let decoder = Inkling2Decoder::quantized_specification(&Inkling2Configuration::inkling_2_mini()).unwrap();

        let first = &decoder.layers[0].experts;
        assert_eq!(first.gate_up.r#type(), &ArrayType::new_static(DataType::U8, [128, 2304, 1152]));
        assert_eq!(
            first.gate_up_scales.as_ref().unwrap().r#type(),
            &ArrayType::new_static(DataType::F8E4M3FN, [128, 2304, 144]),
        );
        assert_eq!(
            first.down_outer_scale.as_ref().unwrap().r#type(),
            &ArrayType::new_static(DataType::F32, [128, 1, 1]),
        );

        let last = &decoder.layers[23].experts;
        assert_eq!(last.down.r#type(), &ArrayType::new_static(DataType::F8E4M3FN, [128, 2304, 1152]));
        assert_eq!(
            last.down_scales.as_ref().unwrap().r#type(),
            &ArrayType::new_static(DataType::F8E8M0FNU, [128, 2304, 36]),
        );
        assert_eq!(last.down_outer_scale, None);
    }
}
