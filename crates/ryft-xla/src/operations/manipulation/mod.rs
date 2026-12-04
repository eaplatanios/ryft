pub mod broadcasting;
pub mod concatenation;
pub mod conversions;
pub mod gathering;
pub mod memory;
pub mod padding;
pub mod reshaping;
pub mod reversing;
pub mod scattering;
pub mod slicing;
pub mod transposition;

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{ArrayType, DataType, FlatProgram, Linearization, TypedProgram, ValueProjection};

    use crate::operations::Operation;
    use crate::sessions::tests::{domain_mesh, read_first_shard};
    use crate::tests::{execution_client, values_to_bytes};
    use crate::{Array, CompilationOptions, Constant, Error, Session, Type};

    /// Specializes `program` at an `f64[size, 4]` input, compiles the primal of `linearization` followed by `pullback`
    /// at an all-ones output cotangent of `output_shape`, and returns the primal output and the gradient with respect
    /// to that input after checking their shapes. The input holds `0, 1, 2, ...` and the remaining inputs are
    /// `indices` with a trailing unit axis, the scalars one and zero, and all-ones updates of `updates_shape`.
    pub(super) fn execute_primal_and_pullback(
        program: &FlatProgram<Session>,
        linearization: &Linearization<Constant, Operation>,
        pullback: &FlatProgram<Session>,
        size: usize,
        indices: &[i32],
        updates_shape: [usize; 2],
        output_shape: &[usize],
    ) -> Result<(Vec<f64>, Vec<f64>), Error> {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build()?.with_device_mesh(mesh.clone());
        let output_type = ArrayType::new_static(DataType::F64, output_shape.to_vec());
        let input_types = vec![
            ArrayType::new_static(DataType::F64, [size, 4]),
            ArrayType::new_static(DataType::I32, [indices.len(), 1]),
            ArrayType::scalar(DataType::I32),
            ArrayType::scalar(DataType::I32),
            ArrayType::new_static(DataType::F64, updates_shape),
            output_type.clone(),
        ];

        let specialized =
            program.clone().specialize(&input_types[..5].iter().cloned().map(Type::from).collect::<Vec<_>>())?;
        assert_eq!(specialized.output_types(), vec![Type::from(output_type)], "n={size}");

        // The compiled closure cannot return errors, so it unwraps them.
        let compiled = crate::compile::<_, Vec<ArrayType>, Vec<ArrayType>>(
            |inputs| {
                let mut inputs = inputs.into_iter().map(|input| input.into_value()).collect::<Vec<_>>();
                let cotangent = inputs.pop().unwrap();
                let context = inputs[0].context().clone();
                let mut outputs = linearization
                    .primal()
                    .interpret_in_context(&context, inputs)
                    .unwrap_or_else(|error| panic!("n={size} primal: {error}\n{}", linearization.primal()));
                let mut pullback_inputs = vec![cotangent];
                pullback_inputs.extend(outputs.split_off(1));
                outputs.extend(
                    pullback
                        .interpret_in_context(&context, pullback_inputs)
                        .unwrap_or_else(|error| panic!("n={size} pullback: {error}\n{pullback}")),
                );
                outputs
                    .into_iter()
                    .map(|output| ValueProjection::<ArrayType>::into_projected(output).unwrap())
                    .collect()
            },
            input_types.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )?;

        let bytes = [
            values_to_bytes(&(0..size * 4).map(|value| value as f64).collect::<Vec<_>>()),
            values_to_bytes(indices),
            values_to_bytes(&[1i32]),
            values_to_bytes(&[0i32]),
            values_to_bytes(&vec![1f64; updates_shape.iter().product()]),
            values_to_bytes(&vec![1f64; output_shape.iter().product()]),
        ];

        let inputs = input_types
            .into_iter()
            .zip(bytes)
            .map(|(r#type, bytes)| Array::from_host_buffer(&session, r#type, mesh.clone(), None, bytes))
            .collect::<Result<Vec<_>, _>>()?;

        let outputs = compiled.executable().execute(&session, inputs)?;
        assert_eq!(outputs.len(), 2, "n={size}");
        for output in &outputs {
            assert_eq!(output.data_type(), DataType::F64);
            assert_eq!(output.mesh(), &mesh);
        }
        assert_eq!(outputs[0].shape().as_slice(), output_shape, "n={size}");
        assert_eq!(outputs[1].shape().as_slice(), &[size, 4], "n={size}");

        Ok((read_first_shard::<f64>(client, &outputs[0]), read_first_shard::<f64>(client, &outputs[1])))
    }
}
