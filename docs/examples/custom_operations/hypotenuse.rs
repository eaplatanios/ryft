// ANCHOR: imports
use ryft::{
    Array, ArrayElement, ArrayType, DataType, Domain, InterpretableOperation,
    InterpretationDriver, Operation, ProgramError, RegionInterface, TypeError,
    Typed,
};
// ANCHOR_END: imports

// ANCHOR: operation
/// Operation that computes `sqrt(a² + b²)` elementwise for two arrays of the
/// same `F32` or `F64` array type.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct HypotenuseOperation;

impl Operation for HypotenuseOperation {
    type Type = ArrayType;

    fn name(&self) -> &'static str {
        "hypotenuse"
    }

    fn infer_output_types(
        &self,
        input_types: &[ArrayType],
        region_interfaces: &[RegionInterface<ArrayType>],
    ) -> Result<Vec<ArrayType>, TypeError> {
        let _ = region_interfaces;
        let [left, right] = input_types else {
            return Err(TypeError::invalid(format!(
                "`hypotenuse` takes 2 inputs but got {}",
                input_types.len(),
            )));
        };

        if !matches!(left.data_type(), DataType::F32 | DataType::F64) {
            return Err(TypeError::invalid(format!(
                "`hypotenuse` takes `F32` or `F64` inputs but got `{left}`",
            )));
        }

        if left != right {
            return Err(TypeError::invalid(format!(
                "`hypotenuse` inputs must have the same type but got `{left}` \
                 and `{right}`",
            )));
        }

        Ok(vec![left.clone()])
    }
}

impl<C: Domain<Type = ArrayType, Value = Array>> InterpretableOperation<C>
    for HypotenuseOperation
{
    fn interpret<D: InterpretationDriver<C>>(
        &self,
        context: &C,
        driver: &D,
        inputs: &[Array],
    ) -> Result<Vec<Array>, ProgramError> {
        let _ = (context, driver);
        let input_types =
            inputs.iter().map(|input| input.r#type().into_owned());
        let output_type =
            self.infer_output_types(&input_types.collect::<Vec<_>>(), &[])?;
        let output_type = output_type.into_iter().next().unwrap();

        // Type inference has restricted both inputs to `F32` or `F64`.
        let output = if output_type.data_type() == DataType::F32 {
            hypotenuse(output_type, &inputs[0], &inputs[1], f32::hypot)?
        } else {
            hypotenuse(output_type, &inputs[0], &inputs[1], f64::hypot)?
        };
        Ok(vec![output])
    }
}

/// Applies `function` to the elements of `left` and `right`, which have
/// `r#type`, pairwise.
fn hypotenuse<T: ArrayElement>(
    r#type: ArrayType,
    left: &Array,
    right: &Array,
    function: fn(T, T) -> T,
) -> Result<Array, ProgramError> {
    let left = left.elements::<T>()?;
    let right = right.elements::<T>()?;
    let output = left
        .into_iter()
        .zip(right)
        .map(|(left, right)| function(left, right))
        .collect::<Vec<_>>();
    Array::from_elements(r#type, &output)
}
// ANCHOR_END: operation
