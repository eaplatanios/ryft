//! Latent shortcut experts of Mistral 5, which combine routed experts in a narrow latent space with one shared expert.

use ryft_checkpoints::ArraySpecification;
use ryft_core::{Add, ArrayMemberType, ArrayOperations, DataType, Mul, Parameter, ProgramError, TopK};
use ryft_macros::Parameterized as ParameterizedDerive;

use crate::experts::{ExpertProjection, ExpertProjector, FloatingExpertProjector, sigmoid_routing};
use crate::layers::{linear, project, rms_norm, static_shape};
use crate::mistral::configuration::Mistral5Configuration;
use crate::mistral::feed_forward::{Mistral5FeedForward, clamped_square};
use crate::parameters::specification;

/// Experts of one Mistral 5 block, i.e., routed experts that read the shortcut input of the block and one shared expert
/// that reads its feed-forward input.
///
/// The router logits are computed in `F32` from the shortcut input `s`. The experts with the largest sums of
/// `sigmoid(logit)` and router bias are selected, with ties going to the expert with the smaller index. Their routing
/// weights are their sigmoid scores (without the bias) normalized to sum to the route scale of the configuration. When
/// all selected scores underflow to zero, they receive equal weights.
///
/// The routed experts operate in a latent space. The block projects `s` down to `z`, every selected expert computes
/// `expert_down · crelu2(expert_up · z)`, and the weighted sum of their outputs is normalized by its root mean square
/// and projected back up to the residual width. The routed expert activations round their soft clamp to the compute
/// type, as the release does, and the projections are computed by a [`FloatingExpertProjector`], which keeps the
/// experts in a floating-point type. The release's `MXFP4` experts are decoded when they are imported.
#[derive(Clone, Debug, PartialEq, Eq, Hash, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
pub struct Mistral5Experts<P: Parameter> {
    /// Router projection of shape `[experts, hidden]`.
    router: P,

    /// Per-expert bias of shape `[experts]` that is added to the routing scores only when selecting experts. The
    /// selection has no gradient, so the language modeling loss does not train it.
    router_bias: P,

    /// Projection of shape `[latent, hidden]` from the shortcut input to the latent space.
    down: P,

    /// First projections of the routed experts, of shape `[experts, expert_size, latent]`, named `w1` in a release.
    expert_up: P,

    /// Second projections of the routed experts, of shape `[experts, latent, expert_size]`, named `w2` in a release.
    expert_down: P,

    /// Normalization gain of shape `[latent]` of the combined routed output.
    norm: P,

    /// Projection of shape `[hidden, latent]` from the latent space back to the residual width.
    up: P,

    /// Shared expert, which every token uses with weight one.
    shared: Mistral5FeedForward<P>,
}

impl Mistral5Experts<ArraySpecification> {
    /// Returns the specification of the experts whose arrays are named with the prefix `prefix`. The routed expert
    /// stacks have names of their own, because a release stores every expert in separate packed arrays.
    pub(super) fn specification(configuration: &Mistral5Configuration, prefix: &str) -> Self {
        let hidden = configuration.hidden_size();
        let experts = configuration.expert_count();
        let latent = configuration.expert_latent_size();
        let size = configuration.expert_size();
        Self {
            router: specification(prefix, "gate.weight", &[experts, hidden]),
            router_bias: specification(prefix, "router_biases", &[experts]),
            down: specification(prefix, "routed_expert_down_proj.weight", &[latent, hidden]),
            expert_up: specification(prefix, "experts.w1.weight", &[experts, size, latent]),
            expert_down: specification(prefix, "experts.w2.weight", &[experts, latent, size]),
            norm: specification(prefix, "routed_expert_norm.weight", &[latent]),
            up: specification(prefix, "routed_expert_up_proj.weight", &[hidden, latent]),
            shared: Mistral5FeedForward::specification(
                configuration,
                &format!("{prefix}.shared_experts"),
                configuration.shared_expert_size(),
            ),
        }
    }
}

impl<V: ArrayOperations + TopK> Mistral5Experts<V>
where
    V::Type: ArrayMemberType,
{
    /// Returns the sum of the routed experts applied to the `shortcut` input and the shared expert applied to the
    /// `input` of the feed-forward branch. Both inputs have shape `[batch, sequence, hidden]` and the result has the
    /// same shape in the compute type. Only the `valid` positions, given as a Boolean array of shape
    /// `[batch, sequence]`, use the routed experts.
    pub(super) fn forward(
        &self,
        configuration: &Mistral5Configuration,
        block: usize,
        shortcut: &V,
        input: &V,
        valid: &V,
    ) -> Result<V, ProgramError> {
        let compute_type = configuration.compute_type();
        let shape = static_shape(shortcut)?;
        let (batch, length, hidden) = (shape[0], shape[1], shape[2]);
        let tokens = batch * length;
        let shortcut = shortcut.reshape([tokens, hidden])?;

        let logits = linear(&shortcut, &self.router, DataType::F32, DataType::F32)?;
        let bias = self.router_bias.convert_element_type(DataType::F32)?;
        let (indices, routing) =
            sigmoid_routing(&logits, &bias, configuration.experts_per_token(), configuration.route_scale())?;

        let latent = project(&shortcut, &self.down, compute_type)?;
        let activate = |hidden: &V, routing: &V| {
            let activation = clamped_square(hidden, configuration.activation_clamp())?;
            Mul::mul(&activation.convert_element_type(DataType::F32)?, routing)?.convert_element_type(compute_type)
        };
        let routed = FloatingExpertProjector::new(compute_type).project_routed(
            (block, configuration.sublayer(block)),
            &latent,
            &indices,
            &routing,
            Some(&valid.reshape([tokens, 1])?),
            [ExpertProjection::Floating(&self.expert_up), ExpertProjection::Floating(&self.expert_down)],
            &activate,
        )?;
        let routed = rms_norm(&routed, Some(&self.norm), configuration.normalization_epsilon())?
            .convert_element_type(compute_type)?;
        let routed = project(&routed, &self.up, compute_type)?.reshape([batch, length, hidden])?;
        Add::add(&routed, &self.shared.forward(configuration, input)?)
    }
}

#[cfg(test)]
mod tests {
    use ryft_core::{Array, Parameterized, Reshape};

    use crate::mistral::tests::{activation, matrix_vector, sigmoid};
    use crate::parameters::random_array;
    use crate::tests::assert_close;

    use super::*;

    /// Returns `x / sqrt(mean(x²) + 1e-5) · gain`.
    fn normalize(input: &[f32], gain: &[f32]) -> Vec<f32> {
        let mean = input.iter().map(|value| value * value).sum::<f32>() / input.len() as f32;
        input.iter().zip(gain).map(|(value, gain)| value / (mean + 1e-5).sqrt() * gain).collect()
    }

    #[test]
    fn test_mistral_5_experts_forward() {
        let configuration = Mistral5Configuration::reduced();
        let experts = Mistral5Experts::specification(&configuration, "layers.2")
            .try_map_parameters(|parameter| random_array(&parameter, 0.0, 0.6, 5))
            .unwrap();
        let hidden = configuration.hidden_size();
        let (count, latent, size) = (configuration.expert_count(), configuration.expert_latent_size(), 8);
        let element = |array: &Array| array.elements::<f32>().unwrap();
        let (router, bias) = (element(&experts.router), element(&experts.router_bias));
        let (down, up, norm) = (element(&experts.down), element(&experts.up), element(&experts.norm));
        let (expert_up, expert_down) = (element(&experts.expert_up), element(&experts.expert_down));

        // Three tokens, the last of which is padding and uses only the shared expert, which has its own test.
        let values = |offset: usize| {
            (0..3 * hidden).map(|index| (((index + offset) * 5 % 13) as f32 - 6.0) / 4.0).collect::<Vec<_>>()
        };
        let (shortcut, input) = (values(0), values(3));
        let array = |values: &[f32]| Array::vector(values.to_vec()).unwrap().reshape([1, 3, hidden]).unwrap();
        let valid = Array::matrix(1, 3, vec![true, true, false]).unwrap();
        let output = experts.forward(&configuration, 1, &array(&shortcut), &array(&input), &valid).unwrap();
        let shared = element(&experts.shared.forward(&configuration, &array(&input)).unwrap());

        let mut expected = Vec::new();
        for token in 0..3 {
            let shortcut = &shortcut[token * hidden..(token + 1) * hidden];
            let shared = &shared[token * hidden..(token + 1) * hidden];
            let logits = matrix_vector(&router, shortcut);
            let key = |expert: usize| sigmoid(logits[expert]) + bias[expert];
            let mut order = (0..count).collect::<Vec<_>>();
            order.sort_by(|first, second| key(*second).total_cmp(&key(*first)));
            let chosen = &order[..2];
            let total = chosen.iter().map(|expert| sigmoid(logits[*expert])).sum::<f32>();
            let latent_input = matrix_vector(&down, shortcut);
            let mut combined = vec![0f32; latent];
            if token < 2 {
                for &expert in chosen {
                    let weight = sigmoid(logits[expert]) / total * 3.16;
                    let first = &expert_up[expert * size * latent..(expert + 1) * size * latent];
                    let second = &expert_down[expert * latent * size..(expert + 1) * latent * size];
                    let hidden = matrix_vector(first, &latent_input).into_iter().map(activation).collect::<Vec<_>>();
                    for (sum, value) in combined.iter_mut().zip(matrix_vector(second, &hidden)) {
                        *sum += weight * value;
                    }
                }
            }
            let routed = matrix_vector(&up, &normalize(&combined, &norm));
            expected.extend(routed.iter().zip(shared).map(|(routed, shared)| routed + shared));
        }
        assert_close(&output.elements::<f32>().unwrap(), &expected, 1e-3);
    }
}
