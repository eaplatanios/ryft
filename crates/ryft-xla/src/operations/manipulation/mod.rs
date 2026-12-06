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

    use ryft_core::{
        ArrayType, DataType, Dimension, DimensionBounds, DimensionVariable, FlatProgram, GatherOptions, Indexing,
        Linearization, ScatterOptions, Shape, TypedProgram, ValueProjection, index,
    };

    use crate::operations::Operation;
    use crate::sessions::tests::{domain_mesh, read_first_shard};
    use crate::tests::{execution_client, values_to_bytes};
    use crate::{Array, CompilationOptions, Constant, Error, Session, Type, compile, stage};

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
        let compiled = crate::compile::<Vec<ArrayType>, Vec<ArrayType>, _>(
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

    #[test]
    fn test_indexing_lower_execution() {
        // Compiled basic and broadcast advanced reads and repeated indexed updates.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let input_types = vec![
            ArrayType::new_static(DataType::F64, [3, 4]),
            ArrayType::new_static(DataType::I64, [2, 1]),
            ArrayType::new_static(DataType::I64, [3]),
            ArrayType::new_static(DataType::F64, [2, 3]),
        ];

        // The traced closure of `compile` is infallible, so it unwraps.
        let compiled = compile::<Vec<ArrayType>, Vec<ArrayType>, _>(
            |inputs| {
                let selection = index![&inputs[1], &inputs[2]];
                vec![
                    inputs[0].at(&index![.. by -1, 1..4 by 2]).get(&GatherOptions::new()).unwrap(),
                    inputs[0].at(&selection).get(&GatherOptions::new()).unwrap(),
                    inputs[0].at(&selection).add(&inputs[3], &ScatterOptions::new()).unwrap(),
                    inputs[0].at(&index![.. by i128::MIN, ...]).get(&GatherOptions::new()).unwrap(),
                ]
            },
            input_types.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let bytes = [
            values_to_bytes(&[0f64, 1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11.]),
            values_to_bytes(&[2i64, 0]),
            values_to_bytes(&[1i64, 1, 3]),
            values_to_bytes(&[1f64; 6]),
        ];
        let inputs = input_types
            .into_iter()
            .zip(bytes)
            .map(|(r#type, bytes)| Array::from_host_buffer(&session, r#type, mesh.clone(), None, bytes))
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        let outputs = compiled.executable().execute(&session, inputs).unwrap();
        assert_eq!(outputs[0].shape().as_slice(), &[3, 2]);
        assert_eq!(read_first_shard::<f64>(client, &outputs[0]), vec![9., 11., 5., 7., 1., 3.]);
        assert_eq!(outputs[1].shape().as_slice(), &[2, 3]);
        assert_eq!(read_first_shard::<f64>(client, &outputs[1]), vec![9., 9., 11., 1., 1., 3.]);

        // Duplicate advanced coordinates contribute twice, and the original input remains a value, not a mutable view.
        assert_eq!(outputs[2].shape().as_slice(), &[3, 4]);
        assert_eq!(
            read_first_shard::<f64>(client, &outputs[2]),
            vec![0., 3., 2., 4., 4., 5., 6., 7., 8., 11., 10., 12.],
        );

        // A huge negative stride selects only the last row and must not wrap when lowered to signed attributes.
        assert_eq!(outputs[3].shape().as_slice(), &[1, 4]);
        assert_eq!(read_first_shard::<f64>(client, &outputs[3]), vec![8., 9., 10., 11.]);
    }

    #[test]
    fn test_indexing_lower_execution_symbolic_extent() {
        // One symbolic indexing graph and its pullback replay at distinct concrete extents, including the normalization
        // of a negative index.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let extent = Dimension::Dynamic(DimensionVariable::new("n", DimensionBounds::new(4, Some(6)).unwrap()));

        // The traced closure of `stage` is infallible, so it unwraps.
        let staged = stage::<Vec<ArrayType>, Vec<ArrayType>, _>(
            |inputs| {
                // Runtime dimension operations live in the mixed IR family. Explicitly retain that family while
                // indexing symbolic extents, and project the array outputs back to the public array signature of
                // `stage`.
                let inputs = inputs.into_iter().map(|input| input.into_value()).collect::<Vec<_>>();
                let selection = index![&inputs[1]];
                vec![
                    inputs[0].at(&selection).get(&GatherOptions::new()).unwrap().into_projected().unwrap(),
                    inputs[0].at(&selection).add(&inputs[2], &ScatterOptions::new()).unwrap().into_projected().unwrap(),
                ]
            },
            vec![
                ArrayType::new(DataType::F64, Shape::new(vec![extent])),
                ArrayType::new_static(DataType::I64, [3]),
                ArrayType::new_static(DataType::F64, [3]),
            ],
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let program = staged.source_program().program().clone();
        let linearization = program.linearize_with_respect_to(&[2]).unwrap();
        let pullback = linearization.pullback().unwrap().into_program();

        let execute = |values: &[f64]| -> Vec<Vec<f64>> {
            let input_types = vec![
                ArrayType::new_static(DataType::F64, [values.len()]),
                ArrayType::new_static(DataType::I64, [3]),
                ArrayType::new_static(DataType::F64, [3]),
                ArrayType::new_static(DataType::F64, [3]),
                ArrayType::new_static(DataType::F64, [values.len()]),
            ];

            // The traced closure of `compile` is infallible, so it unwraps.
            let compiled = compile::<Vec<ArrayType>, Vec<ArrayType>, _>(
                |inputs| {
                    let mut inputs = inputs.into_iter().map(|input| input.into_value()).collect::<Vec<_>>();
                    let mut cotangents = inputs.split_off(3);
                    let context = inputs[0].context().clone();
                    let mut outputs = linearization.primal().interpret_in_context(&context, inputs).unwrap();
                    cotangents.extend(outputs.split_off(2));
                    outputs.extend(pullback.interpret_in_context(&context, cotangents).unwrap());
                    outputs
                        .into_iter()
                        .map(|output| ValueProjection::<ArrayType>::into_projected(output).unwrap())
                        .collect()
                },
                input_types.clone(),
                &session,
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap();
            let bytes = [
                values_to_bytes(values),
                values_to_bytes(&[1i64, 1, -1]),
                values_to_bytes(&[10f64, 20., 30.]),
                values_to_bytes(&[0f64; 3]),
                values_to_bytes(values),
            ];
            let inputs = input_types
                .into_iter()
                .zip(bytes)
                .map(|(r#type, bytes)| Array::from_host_buffer(&session, r#type, mesh.clone(), None, bytes))
                .collect::<Result<Vec<_>, _>>()
                .unwrap();
            let outputs = compiled.executable().execute(&session, inputs).unwrap();
            outputs.iter().map(|output| read_first_shard::<f64>(client, output)).collect()
        };

        assert_eq!(execute(&[1., 2., 3., 4.]), vec![vec![2., 2., 4.], vec![1., 32., 3., 34.], vec![2., 2., 4.]]);
        assert_eq!(
            execute(&[1., 2., 3., 4., 5.]),
            vec![vec![2., 2., 5.], vec![1., 32., 3., 4., 35.], vec![2., 2., 5.]],
        );
    }
}
