//! Linear projections with the optional calibration bounds shared by Gemma 4 audio and vision encoders.

use ryft_checkpoints::ArraySpecification;
use ryft_core::{ArrayMemberType, ArrayOperations, ArrayType, DataType, Parameter, ProgramError};
use ryft_macros::Parameterized;

use crate::layers::project;

/// A bias-free projection with optional scalar clipping bounds on its inputs and outputs. The four bounds are
/// calibration data. Exclude them from weight decay and other optimizer updates.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
#[ryft(crate = "ryft_core")]
pub struct Gemma4ClippedLinear<P: Parameter> {
    /// Projection matrix of shape `[output, input]`.
    weight: P,

    /// Clipping bounds in the order input minimum, input maximum, output minimum and output maximum.
    bounds: Option<(P, P, P, P)>,
}

impl Gemma4ClippedLinear<ArraySpecification> {
    /// Describes the matrix and, for a calibrated projection, the four named scalars stored with it.
    pub(super) fn specification(name: &str, input: usize, output: usize, clipped: bool) -> Self {
        Self {
            weight: ArraySpecification::new(
                format!("{name}.linear.weight"),
                ArrayType::new_static(DataType::F32, [output, input]),
            ),
            bounds: clipped.then(|| {
                let bound = |suffix: &str| {
                    ArraySpecification::new(format!("{name}.{suffix}"), ArrayType::scalar(DataType::F32))
                };
                (bound("input_min"), bound("input_max"), bound("output_min"), bound("output_max"))
            }),
        }
    }
}

impl<V: ArrayOperations> Gemma4ClippedLinear<V>
where
    V::Type: ArrayMemberType,
{
    /// Projects the trailing dimension of `input`, accumulating in `F32` and returning `compute_type` values.
    pub(super) fn forward(&self, input: &V, compute_type: DataType) -> Result<V, ProgramError> {
        let clip = |value: &V, minimum: &V, maximum: &V| {
            value.clamp(
                &minimum.stop_gradient()?.convert_element_type(compute_type)?,
                &maximum.stop_gradient()?.convert_element_type(compute_type)?,
            )
        };

        let input = input.convert_element_type(compute_type)?;
        let input = match &self.bounds {
            Some((minimum, maximum, _, _)) => clip(&input, minimum, maximum)?,
            None => input,
        };

        let output = project(&input, &self.weight, compute_type)?;
        match &self.bounds {
            Some((_, _, minimum, maximum)) => clip(&output, minimum, maximum),
            None => Ok(output),
        }
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{Array, Parameterized, Typed};

    use super::*;

    #[test]
    fn test_gemma_4_clipped_linear_specification() {
        let specification = Gemma4ClippedLinear::specification("query", 3, 2, true);
        assert_eq!(specification.weight.r#type(), &ArrayType::new_static(DataType::F32, [2, 3]));
        assert_eq!(
            specification.parameters().map(ArraySpecification::name).collect::<Vec<_>>(),
            ["query.linear.weight", "query.input_min", "query.input_max", "query.output_min", "query.output_max"],
        );
        assert_eq!(Gemma4ClippedLinear::specification("query", 3, 2, false).parameter_count(), 1);
    }

    #[test]
    fn test_gemma_4_clipped_linear_forward() {
        let input = Array::matrix(2, 1, vec![-4f32, 8.0]).unwrap();
        let weight = Array::matrix(1, 1, vec![2f32]).unwrap();
        let mut projection = Gemma4ClippedLinear { weight, bounds: None };
        let output = projection.forward(&input, DataType::F32).unwrap();
        assert_eq!(output.elements::<f32>().unwrap(), [-8.0, 16.0]);

        // Only the negative row saturates before the projection. The positive one saturates afterwards.
        projection.bounds = Some((
            Array::scalar(-3f32).unwrap(),
            Array::scalar(10f32).unwrap(),
            Array::scalar(-10f32).unwrap(),
            Array::scalar(5f32).unwrap(),
        ));
        let output = projection.forward(&input, DataType::BF16).unwrap();
        assert_eq!(output.r#type().data_type(), DataType::BF16);
        assert_eq!(output.converted_to(DataType::F32).unwrap().elements::<f32>().unwrap(), [-6.0, 5.0]);
    }
}
