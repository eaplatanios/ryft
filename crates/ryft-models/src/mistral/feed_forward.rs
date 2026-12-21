//! Dense feed-forward networks of Mistral 5, which also serve as the shared expert of the expert blocks.

use ryft_checkpoints::ArraySpecification;
use ryft_core::{ArrayMemberType, ArrayOperations, DataType, Mul, Parameter, ProgramError};
use ryft_macros::Parameterized as ParameterizedDerive;

use crate::layers::{linear, project, scale};
use crate::mistral::configuration::Mistral5Configuration;
use crate::parameters::specification;

/// Ungated two-layer feed-forward network `down · crelu2(up · x)`, where `crelu2(x) = relu(c · tanh(x / c))²` and `c`
/// is the activation clamp of the configuration. The hidden activations are computed in `F32` and rounded to the
/// compute type once, before the second projection.
#[derive(Clone, Debug, PartialEq, Eq, Hash, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
pub struct Mistral5FeedForward<P: Parameter> {
    /// First projection, of shape `[size, hidden]`, named `w1` in a release.
    up: P,

    /// Second projection, of shape `[hidden, size]`, named `w2` in a release.
    down: P,
}

impl Mistral5FeedForward<ArraySpecification> {
    /// Returns the specification of a network of hidden width `size` whose arrays are named with the prefix `prefix`.
    pub(super) fn specification(configuration: &Mistral5Configuration, prefix: &str, size: usize) -> Self {
        let hidden = configuration.hidden_size();
        Self {
            up: specification(prefix, "w1.weight", &[size, hidden]),
            down: specification(prefix, "w2.weight", &[hidden, size]),
        }
    }
}

impl<V: ArrayOperations> Mistral5FeedForward<V>
where
    V::Type: ArrayMemberType,
{
    /// Applies this network to `input` of shape `[..., hidden]` and returns an array of the same shape in the compute
    /// type.
    pub(super) fn forward(&self, configuration: &Mistral5Configuration, input: &V) -> Result<V, ProgramError> {
        let compute_type = configuration.compute_type();
        let hidden = linear(input, &self.up, compute_type, DataType::F32)?;
        let activation =
            clamped_square(&hidden, configuration.activation_clamp())?.convert_element_type(compute_type)?;
        project(&activation, &self.down, compute_type)
    }
}

/// Returns `relu(clamp · tanh(input / clamp))²`. The soft clamp is computed in `F32` and rounded to the data type of
/// `input`, in which the rectification and the square are then computed.
pub(super) fn clamped_square<V: ArrayOperations>(input: &V, clamp: f64) -> Result<V, ProgramError>
where
    V::Type: ArrayMemberType,
{
    let data_type = input.r#type().as_array_type()?.data_type();
    let clamped = scale(&scale(&input.convert_element_type(DataType::F32)?, 1.0 / clamp)?.tanh()?, clamp)?
        .convert_element_type(data_type)?;
    let rectified = clamped.maximum(&clamped.zero_like()?)?;
    Mul::mul(&rectified, &rectified)
}

#[cfg(test)]
mod tests {
    use ryft_core::{Array, Parameterized};

    use crate::mistral::tests::{activation, matrix_vector};
    use crate::parameters::random_array;
    use crate::tests::assert_close;

    use super::*;

    #[test]
    fn test_mistral_5_feed_forward_forward() {
        let configuration = Mistral5Configuration::reduced();
        let network = Mistral5FeedForward::specification(&configuration, "ffn", configuration.feed_forward_size())
            .try_map_parameters(|parameter| random_array(&parameter, 0.0, 0.5, 3))
            .unwrap();
        let (up, down) = (network.up.elements::<f32>().unwrap(), network.down.elements::<f32>().unwrap());
        let hidden = configuration.hidden_size();

        let input = (0..2 * hidden).map(|index| ((index * 7 % 11) as f32 - 5.0) / 3.0).collect::<Vec<_>>();
        let output = network.forward(&configuration, &Array::matrix(2, hidden, input.clone()).unwrap()).unwrap();

        let expected = input
            .chunks(hidden)
            .flat_map(|row| {
                let activations = matrix_vector(&up, row).into_iter().map(activation).collect::<Vec<_>>();
                matrix_vector(&down, &activations)
            })
            .collect::<Vec<_>>();
        assert_close(&output.elements::<f32>().unwrap(), &expected, 1e-4);
    }

    #[test]
    fn test_clamped_square() {
        let input = Array::vector(vec![-3f32, 0.0, 0.5, 4.0, 40.0]).unwrap();
        let output = clamped_square(&input, 16.0).unwrap();
        let expected = [-3f32, 0.0, 0.5, 4.0, 40.0].map(activation);
        assert_close(&output.elements::<f32>().unwrap(), &expected, 1e-4);
    }
}
