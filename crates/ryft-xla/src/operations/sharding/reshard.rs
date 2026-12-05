use ryft_core::macros::check_count;
use ryft_core::{ArrayType, ReshardOperation};
use ryft_mlir::ValueRef;

use crate::{Error, LowerableOperation, LoweringContext, OpenDimensions, ProgramLoweringOperation};

impl LowerableOperation for ReshardOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = (input_types, output_types);
        check_count!("input", input_values, 1, ProgramError);

        // The target names only the axes that types govern, so every dimension stays open over auto axes,
        // where the compiler places the value, as JAX lowers `reshard` on a mesh with auto axes.
        let value = context.lower_sharding_constraint(
            self.sharding(),
            input_values[0],
            OpenDimensions::All,
            &mut context.block(),
            context.location(),
        )?;

        Ok(vec![value])
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Add, Array as CoreArray, ArrayType, Cos, DataType, Device, DeviceMesh, Dimension, DomainTracer, LogicalMesh,
        MeshAxis, MeshAxisType, Mul, ProgramError, ProjectedValue, Reduce, Reshard, Shape, ShardMapOptions, Sharding,
        ShardingDimension, Sin, Typed, ValueProjection, auto_axes, differentiate_at, explicit_axes, shard_map,
    };
    use ryft_pjrt::Client;

    use crate::lowering::tests::{dynamic_dimension, shard_map_module};
    use crate::sessions::tests::{read_first_shard, two_device_mesh};
    use crate::tests::{cpu_client, read_addressable_f32s, shard_values, values_from_bytes, values_to_bytes};
    use crate::{
        Array, ArrayCompilationTracer, ArrayTracer, CompilationOptions, CompiledFunction, Error, FromPjrt,
        ProgramLoweringExtension, ProgramLoweringOptions, Session, TracedProgram, compile, trace,
    };

    /// Returns `logical_mesh` over the addressable devices of `client`.
    fn device_mesh(client: &Client<'_>, logical_mesh: LogicalMesh) -> Result<DeviceMesh, Error> {
        let devices = client.addressable_devices()?.iter().map(Device::from_pjrt).collect::<Result<Vec<_>, _>>()?;
        Ok(DeviceMesh::new(logical_mesh, devices)?)
    }

    /// Four-device mesh whose axes `x` and `y` are both explicit.
    fn explicit_mesh() -> Result<LogicalMesh, Error> {
        Ok(LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit)?,
            MeshAxis::new("y", 2, MeshAxisType::Explicit)?,
        ])?)
    }

    /// Sharding over `mesh` that places each dimension along the axis that `dimensions` names for it, or replicates it
    /// where `dimensions` has [`None`].
    fn sharding(mesh: &LogicalMesh, dimensions: &[Option<&str>]) -> Result<Sharding, Error> {
        let dimensions = dimensions
            .iter()
            .map(|axis| axis.map_or_else(ShardingDimension::replicated, |axis| ShardingDimension::sharded([axis])))
            .collect();
        Ok(Sharding::new(mesh.clone(), dimensions)?)
    }

    #[test]
    fn test_reshard_operation_lower() -> Result<(), Error> {
        // On a mesh without auto axes, the constraint closes every dimension at the target.
        let mesh = explicit_mesh()?;
        let input_type =
            ArrayType::new_static(DataType::F32, [4, 2]).with_sharding(sharding(&mesh, &[Some("x"), Some("y")])?)?;
        let target = sharding(&mesh, &[Some("y"), None])?;
        let traced: TracedProgram<ArrayType, ArrayType> = trace(
            {
                let target = target.clone();
                // The traced closure is infallible, so it unwraps.
                move |input: ArrayTracer| input.reshard(&target).unwrap()
            },
            input_type.clone(),
        )?;
        assert_eq!(
            traced.to_rendered_mlir("main", &ProgramLoweringOptions::new())?,
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2, "y"=2]>
                  func.func @main(%arg0: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) -> (tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}], replicated={"x"}>}) {
                    %0 = sdy.sharding_constraint %arg0 <@mesh, [{"y"}, {}], replicated={"x"}> : tensor<4x2xf32>
                    return %0 : tensor<4x2xf32>
                  }
                }
            "#},
        );

        // Executed on four devices, each device holds the rows that its position along `y` selects, with the type
        // and the elements of the reference.
        let client = cpu_client(4);
        let session = Session::builder().client(client).build()?;
        let values = values_to_bytes(&[0f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        let input = Array::from_host_buffer(
            &session,
            input_type.clone(),
            device_mesh(client, mesh.clone())?,
            None,
            values.as_slice(),
        )?;
        let output = input.reshard(&target)?;
        let reference = CoreArray::new(input_type, values)?.reshard(&target)?;
        assert_eq!(output.r#type(), reference.r#type());
        assert_eq!(output.copy_to_host_bytes()?, reference.logical_bytes());
        assert_eq!(
            shard_values(&output),
            vec![
                vec![0f32, 1.0, 2.0, 3.0],
                vec![4.0, 5.0, 6.0, 7.0],
                vec![0.0, 1.0, 2.0, 3.0],
                vec![4.0, 5.0, 6.0, 7.0],
            ],
        );

        // On a mesh with the auto axis `y`, every dimension stays open for the compiler to place along `y`, as JAX
        // lowers `reshard`.
        let mesh = mesh.with_axis_types(["y"], MeshAxisType::Auto)?;
        let input_type =
            ArrayType::new_static(DataType::F32, [4, 2]).with_sharding(sharding(&mesh, &[Some("x"), None])?)?;
        let target = Sharding::replicated(mesh, 2);
        let traced: TracedProgram<ArrayType, ArrayType> = trace(
            // The traced closure is infallible, so it unwraps.
            move |input: ArrayTracer| input.reshard(&target).unwrap(),
            input_type,
        )?;
        assert_eq!(
            traced.to_rendered_mlir("main", &ProgramLoweringOptions::new())?,
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2, "y"=2]>
                  func.func @main(%arg0: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) -> (tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}, {?}], replicated={"x"}>}) {
                    %0 = sdy.sharding_constraint %arg0 <@mesh, [{?}, {?}], replicated={"x"}> : tensor<4x2xf32>
                    return %0 : tensor<4x2xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_reshard_operation_lower_omits_bound_manual_axes() -> Result<(), Error> {
        // Inside a `shard_map` body over the manual axis `x`, the constraints name only the explicit axis `y`.
        let mesh = explicit_mesh()?.with_axis_types(["x"], MeshAxisType::Manual)?;
        let boundary = sharding(&mesh, &[Some("x"), None])?;
        let along_y = sharding(&mesh, &[None, Some("y")])?;
        let replicated = Sharding::replicated(mesh.clone(), 2);
        let module = shard_map_module::<_, ArrayType, ArrayType>(
            |_, input: ArrayTracer| input.reshard(&along_y)?.reshard(&replicated),
            ArrayType::new_static(DataType::F32, [4, 2]),
            mesh,
            boundary.clone(),
            boundary,
            ShardMapOptions::new(),
        )?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2, "y"=2]>
                  func.func @main(%arg0: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}], replicated={"y"}>}) -> (tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}], replicated={"y"}>}) {
                    %0 = sdy.manual_computation(%arg0) in_shardings=[<@mesh, [{"x", ?}, {?}], replicated={"y"}>] out_shardings=[<@mesh, [{"x", ?}, {?}], replicated={"y"}>] manual_axes={"x"} (%arg1: tensor<2x2xf32>) {
                      %1 = sdy.sharding_constraint %arg1 <@mesh, [{}, {"y"}]> : tensor<2x2xf32>
                      %2 = sdy.sharding_constraint %1 <@mesh, [{}, {}], replicated={"y"}> : tensor<2x2xf32>
                      sdy.return %2 : tensor<2x2xf32>
                    } : (tensor<4x2xf32>) -> tensor<4x2xf32>
                    return %0 : tensor<4x2xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_reshard_operation_lower_keeps_pending_reductions() -> Result<(), Error> {
        // A reshard restates the pending sum along the explicit axis `m`, so the value keeps it on a mesh whose axis
        // `d` is auto, although the constraint leaves its dimension open there. The contributions 1 on `m = 0` and 2
        // on `m = 1` sum to 3, and twice that is 6.
        let client = cpu_client(4);
        let session = Session::builder().client(client).build()?;
        let logical_mesh = LogicalMesh::new(vec![
            MeshAxis::new("d", 2, MeshAxisType::Auto)?,
            MeshAxis::new("m", 2, MeshAxisType::Explicit)?,
        ])?;
        let mesh = device_mesh(client, logical_mesh.clone())?;
        let unreduced = Sharding::replicated(logical_mesh, 1).with_unreduced_axes(["m"])?;
        let input_type = ArrayType::new_static(DataType::F32, [4]).with_sharding(unreduced.clone())?;
        let traced: TracedProgram<ArrayType, ArrayType> = trace(
            {
                let unreduced = unreduced.clone();
                // The traced closure is infallible, so it unwraps.
                move |input: ArrayTracer| {
                    let resharded = input.reshard(&unreduced).unwrap();
                    resharded.clone() + resharded
                }
            },
            input_type.clone(),
        )?;
        assert_eq!(
            traced.to_rendered_mlir("main", &ProgramLoweringOptions::new())?,
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["d"=2, "m"=2]>
                  func.func @main(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}], unreduced={"m"}>}) -> (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}], unreduced={"m"}>}) {
                    %0 = sdy.sharding_constraint %arg0 <@mesh, [{?}], unreduced={"m"}> : tensor<4xf32>
                    %1 = stablehlo.add %0, %0 : tensor<4xf32>
                    %2 = sdy.sharding_constraint %1 <@mesh, [{}], unreduced={"m"}> : tensor<4xf32>
                    return %2 : tensor<4xf32>
                  }
                }
            "#},
        );

        // Devices are ordered as `(d, m)`, so `m` selects the contribution of each device.
        let shards = mesh
            .devices()
            .iter()
            .zip([1f32, 2.0, 1.0, 2.0])
            .map(|(device, contribution)| {
                let values = [contribution, 2.0 * contribution, 3.0 * contribution, 4.0 * contribution];
                (device.id(), Arc::<[u8]>::from(values_to_bytes(&values)))
            })
            .collect::<Vec<_>>();
        let input =
            Array::from_host_shards(&session, input_type.clone(), mesh.clone(), Some(unreduced.clone()), shards)?;
        let compiled: CompiledFunction<ArrayType, ArrayType> = compile(
            // The traced closure of `compile` is infallible, so it unwraps.
            move |input: ArrayCompilationTracer| {
                let resharded = input.reshard(&unreduced).unwrap();
                resharded.clone() + resharded
            },
            input_type,
            &session,
            CompilationOptions::new(mesh),
        )?;
        let output = compiled.executable().execute(&session, input)?;
        assert_eq!(output.copy_to_host()?.elements::<f32>()?, vec![6.0, 12.0, 18.0, 24.0]);
        Ok(())
    }

    #[test]
    fn test_reshard_operation_lower_keeps_pending_reductions_across_instructions() -> Result<(), Error> {
        // An open constraint that carries a pending sum right on the result of an `add` lets Shardy drop that sum, so
        // a reshard after an `add` stays right only because the lowering closes the output of every instruction that
        // carries a pending reduction (`%2` below) before the reshard constrains it again. No reshard can complete the
        // sum, which the readback does. The contributions 1 on `m = 0` and 2 on `m = 1` sum to 3, and twice that is 6.
        let client = cpu_client(4);
        let session = Session::builder().client(client).build()?;
        let logical_mesh = LogicalMesh::new(vec![
            MeshAxis::new("d", 2, MeshAxisType::Auto)?,
            MeshAxis::new("m", 2, MeshAxisType::Explicit)?,
        ])?;
        let mesh = device_mesh(client, logical_mesh.clone())?;
        let unreduced = Sharding::replicated(logical_mesh.clone(), 1).with_unreduced_axes(["m"])?;
        let input_type = ArrayType::new_static(DataType::F32, [4]).with_sharding(unreduced.clone())?;
        let traced: TracedProgram<ArrayType, ArrayType> = trace(
            {
                let unreduced = unreduced.clone();
                // The traced closure is infallible, so it unwraps.
                move |input: ArrayTracer| {
                    let resharded = input.reshard(&unreduced).unwrap();
                    (resharded.clone() + resharded).reshard(&unreduced).unwrap()
                }
            },
            input_type.clone(),
        )?;
        assert_eq!(
            traced.to_rendered_mlir("main", &ProgramLoweringOptions::new())?,
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["d"=2, "m"=2]>
                  func.func @main(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}], unreduced={"m"}>}) -> (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}], unreduced={"m"}>}) {
                    %0 = sdy.sharding_constraint %arg0 <@mesh, [{?}], unreduced={"m"}> : tensor<4xf32>
                    %1 = stablehlo.add %0, %0 : tensor<4xf32>
                    %2 = sdy.sharding_constraint %1 <@mesh, [{}], unreduced={"m"}> : tensor<4xf32>
                    %3 = sdy.sharding_constraint %2 <@mesh, [{?}], unreduced={"m"}> : tensor<4xf32>
                    return %3 : tensor<4xf32>
                  }
                }
            "#},
        );

        // Devices are ordered as `(d, m)`, so `m` selects the contribution of each device.
        let shards = mesh
            .devices()
            .iter()
            .zip([1f32, 2.0, 1.0, 2.0])
            .map(|(device, contribution)| {
                let values = [contribution, 2.0 * contribution, 3.0 * contribution, 4.0 * contribution];
                (device.id(), Arc::<[u8]>::from(values_to_bytes(&values)))
            })
            .collect::<Vec<_>>();
        let input =
            Array::from_host_shards(&session, input_type.clone(), mesh.clone(), Some(unreduced.clone()), shards)?;
        let compiled: CompiledFunction<ArrayType, ArrayType> = compile(
            // The traced closure of `compile` is infallible, so it unwraps.
            move |input: ArrayCompilationTracer| {
                let resharded = input.reshard(&unreduced).unwrap();
                (resharded.clone() + resharded).reshard(&unreduced).unwrap()
            },
            input_type,
            &session,
            CompilationOptions::new(mesh),
        )?;
        let output = compiled.executable().execute(&session, input)?;

        // The reference doubles the completed sum of the contributions.
        let completed = CoreArray::new(
            ArrayType::new_static(DataType::F32, [4]).with_sharding(Sharding::replicated(logical_mesh, 1))?,
            values_to_bytes(&[3f32, 6.0, 9.0, 12.0]),
        )?;
        let reference = completed.add(&completed)?;
        assert_eq!(output.copy_to_host_bytes()?, reference.logical_bytes());
        Ok(())
    }

    #[test]
    fn test_reshard_operation_lower_uneven_splits() -> Result<(), Error> {
        // A reshard may split an extent that the mesh axis does not divide, inside a program whose boundary is
        // replicated, whether the extent is static or bounded dynamic (which takes the path without Shardy).
        let client = cpu_client(2);
        let session = Session::builder().client(client).build()?;
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let sharded = sharding(mesh.logical_mesh(), &[Some("x")])?;
        let concrete_type = ArrayType::new_static(DataType::F32, [3]).with_sharding(replicated.clone())?;
        let values = values_to_bytes(&[0.5f32, 1.5, 2.5]);
        let reference = CoreArray::new(concrete_type.clone(), values.clone())?.reshard(&sharded)?;
        let reference = reference.add(&reference)?.reshard(&replicated)?;
        let input = Array::from_host_buffer(&session, concrete_type.clone(), mesh.clone(), None, values.as_slice())?;
        let dynamic_type = ArrayType::new(DataType::F32, Shape::new(vec![dynamic_dimension("n", Some(6))]))
            .with_sharding(replicated.clone())?;
        for input_type in [concrete_type, dynamic_type] {
            let (sharded, replicated) = (sharded.clone(), replicated.clone());
            let compiled: CompiledFunction<ArrayType, ArrayType> = compile(
                // The traced closure of `compile` is infallible, so it unwraps.
                move |input: ArrayCompilationTracer| {
                    let split = input.reshard(&sharded).unwrap();
                    (split.clone() + split).reshard(&replicated).unwrap()
                },
                input_type,
                &session,
                CompilationOptions::new(mesh.clone()),
            )?;
            let output = compiled.executable().execute(&session, input.clone())?;
            assert_eq!(output.r#type(), reference.r#type());
            assert_eq!(output.copy_to_host_bytes()?, reference.logical_bytes());
            assert_eq!(shard_values(&output), vec![vec![1f32, 3.0, 5.0], vec![1.0, 3.0, 5.0]]);
        }
        Ok(())
    }

    #[test]
    fn test_reshard_operation_lower_chains_into_one_program() -> Result<(), Error> {
        // Several reshards inside one `compile` body compile into one program with chained `sdy.sharding_constraint`
        // operations, which yields one cache entry and one PJRT execution per call. The mesh axis is explicit, so each
        // reshard is a tracked transition and the final replicated sharding governs the output buffer.
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let session = Session::builder().client(client).build()?;
        let sharded = sharding(mesh.logical_mesh(), &[Some("x")])?;
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let input_type =
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)])).with_sharding(sharded.clone())?;
        let compiled: CompiledFunction<ArrayType, ArrayType> = compile(
            // The traced closure of `compile` is infallible, so it unwraps.
            move |x| {
                let a = x.reshard(&replicated).unwrap();
                let b = a.sin().unwrap().reshard(&sharded).unwrap();
                b.sin().unwrap().reshard(&replicated).unwrap()
            },
            input_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )?;
        assert_eq!(session.cached_program_count(), 1, "three staged reshards should compile into one program");

        let values = [0.1f32, 0.2, 0.3, 0.4];
        let input = Array::from_host_buffer(&session, input_type, mesh, None, values_to_bytes(&values).as_slice())?;
        let output = compiled.executable().execute(&session, input)?;

        // The last reshard replicates the output, so every device holds the whole vector.
        let observed = read_first_shard::<f32>(client, &output);
        for (got, &input) in observed.iter().zip(values.iter()) {
            let expected = input.sin().sin();
            assert!((got - expected).abs() < 1e-5, "got {got}, expected ~{expected}");
        }
        Ok(())
    }

    #[test]
    fn test_reshard_operation_lower_auto_axes() -> Result<(), Error> {
        // `auto_axes` switches `x` to auto through reshards, so the reshard into the function leaves the dimension
        // that `x` placed open and the reshard out of it restates the output sharding.
        let client = cpu_client(4);
        let session = Session::builder().client(client).build()?;
        let logical_mesh = explicit_mesh()?;
        let mesh = device_mesh(client, logical_mesh.clone())?;
        let input_type = ArrayType::new_static(DataType::F32, [4, 2])
            .with_sharding(sharding(&logical_mesh, &[Some("x"), Some("y")])?)?;
        let output_sharding = sharding(&logical_mesh, &[Some("x")])?;
        let traced: TracedProgram<ArrayType, ArrayType> = trace(
            {
                let output_sharding = output_sharding.clone();
                // The traced closure is infallible, so it unwraps.
                move |input: ArrayTracer| {
                    auto_axes(
                        |input: ArrayTracer| {
                            let sine = input.sin()?;
                            sine.add(&sine)?.reduce_sum(&[1], None)
                        },
                        input,
                        Some(&["x"]),
                        output_sharding,
                    )
                    .unwrap()
                }
            },
            input_type.clone(),
        )?;
        assert_eq!(
            traced.to_rendered_mlir("main", &ProgramLoweringOptions::new())?,
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2, "y"=2]>
                  func.func @main(%arg0: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) -> (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}], replicated={"y"}>}) {
                    %0 = sdy.sharding_constraint %arg0 <@mesh, [{?}, {"y", ?}]> : tensor<4x2xf32>
                    %1 = stablehlo.sine %0 : tensor<4x2xf32>
                    %cst = stablehlo.constant dense<1.17549435E-38> : tensor<f32>
                    %2 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
                    %3 = stablehlo.abs %0 : tensor<4x2xf32>
                    %4 = stablehlo.compare LT, %3, %2, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
                    %5 = stablehlo.select %4, %0, %1 : tensor<4x2xi1>, tensor<4x2xf32>
                    %6 = stablehlo.add %5, %5 : tensor<4x2xf32>
                    %cst_0 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                    %7 = stablehlo.reduce(%6 init: %cst_0) applies stablehlo.add across dimensions = [1] : (tensor<4x2xf32>, tensor<f32>) -> tensor<4xf32>
                    %8 = sdy.sharding_constraint %7 <@mesh, [{"x"}], replicated={"y"}> : tensor<4xf32>
                    return %8 : tensor<4xf32>
                  }
                }
            "#},
        );

        // Compiled as one program, whose values use meshes that differ only in axis types, and executed eagerly, the
        // switch has the values of the JAX oracle `auto_axes(x)`, with each device holding the rows of its position
        // along `x`.
        let expected = vec![
            vec![1.682_941_9_f32, 2.100_834_8],
            vec![1.682_941_9, 2.100_834_8],
            vec![-3.431_453_7, 0.755_142_2],
            vec![-3.431_453_7, 0.755_142_2],
        ];
        let input = Array::from_host_buffer(
            &session,
            input_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes(&[0f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]),
        )?;
        let compiled: CompiledFunction<ArrayType, ArrayType> = compile(
            {
                let output_sharding = output_sharding.clone();
                // The traced closure of `compile` is infallible, so it unwraps.
                move |input: ArrayCompilationTracer| {
                    auto_axes(
                        |input: ArrayCompilationTracer| {
                            let sine = input.sin()?;
                            sine.add(&sine)?.reduce_sum(&[1], None)
                        },
                        input,
                        Some(&["x"]),
                        output_sharding,
                    )
                    .unwrap()
                }
            },
            input_type,
            &session,
            CompilationOptions::new(mesh),
        )?;
        let output = compiled.executable().execute(&session, input.clone())?;
        assert_eq!(output.r#type().sharding(), Some(&output_sharding));
        assert_eq!(read_addressable_f32s(&output), expected);

        let output = auto_axes(
            |input: Array| {
                let sine = input.sin()?;
                sine.add(&sine)?.reduce_sum(&[1], None)
            },
            input,
            Some(&["x"]),
            output_sharding.clone(),
        )
        .map_err(ProgramError::from)?;
        assert_eq!(output.r#type().sharding(), Some(&output_sharding));
        assert_eq!(read_addressable_f32s(&output), expected);
        Ok(())
    }

    #[test]
    fn test_reshard_operation_lower_auto_axes_of_shard_map_outputs() -> Result<(), Error> {
        // An eager `shard_map` over the mesh with `x` manual returns its output typed over the explicit mesh of its
        // input, as JAX's `shard_map` types its outputs over its context mesh, so `auto_axes` switches it directly.
        let client = cpu_client(4);
        let session = Session::builder().client(client).build()?;
        let logical_mesh = explicit_mesh()?;
        let map_mesh = logical_mesh.with_axis_types(["x"], MeshAxisType::Manual)?;
        let mesh = device_mesh(client, logical_mesh.clone())?;
        let input_sharding = sharding(&logical_mesh, &[Some("x"), Some("y")])?;
        let map_sharding = sharding(&map_mesh, &[Some("x"), Some("y")])?;
        let input_type = ArrayType::new_static(DataType::F32, [4, 2]).with_sharding(input_sharding.clone())?;
        let input = Array::from_host_buffer(
            &session,
            input_type.clone(),
            mesh,
            None,
            values_to_bytes(&[0f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]),
        )?;
        let doubled = shard_map(
            |input: ProjectedValue<ArrayType, DomainTracer<Session>>| Ok(input.clone() + input),
            input,
            map_mesh,
            map_sharding.clone(),
            map_sharding,
            ShardMapOptions::new(),
        )
        .map_err(ProgramError::from)?;
        assert_eq!(doubled.r#type().as_ref(), &input_type);
        let output = auto_axes(|doubled: Array| doubled.sin(), doubled, Some(&["y"]), input_sharding.clone())
            .map_err(ProgramError::from)?;
        assert_eq!(output.r#type().sharding(), Some(&input_sharding));

        // Each device holds the sines of its `2x1` block of the doubled matrix, whose rows its position along `x` and
        // whose column its position along `y` selects.
        let expected =
            [[0.0f32, -0.7568025], [0.9092974, -0.2794155], [0.98935825, -0.53657292], [-0.544_021_1, 0.990_607_4]];
        let actual = read_addressable_f32s(&output);
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert_eq!(actual.len(), expected.len());
            for (actual, expected) in actual.iter().zip(expected) {
                assert!((actual - expected).abs() < 1e-5, "got {actual}, expected {expected}");
            }
        }
        Ok(())
    }

    #[test]
    fn test_reshard_operation_lower_explicit_axes() -> Result<(), Error> {
        // `explicit_axes` switches `x` to explicit through reshards, so the reshard into the function places the
        // dimension along `x` and leaves it open along the auto axis `y`, and the reshard out of it is replicated.
        let client = cpu_client(4);
        let session = Session::builder().client(client).build()?;
        let logical_mesh = explicit_mesh()?.with_axis_types(["x", "y"], MeshAxisType::Auto)?;
        let mesh = device_mesh(client, logical_mesh.clone())?;
        let input_type = ArrayType::new_static(DataType::F32, [4, 2])
            .with_sharding(Sharding::replicated(logical_mesh.clone(), 2))?;
        let input_sharding = sharding(&logical_mesh, &[Some("x"), None])?;
        let output_sharding = Sharding::replicated(logical_mesh, 1);
        let traced: TracedProgram<ArrayType, ArrayType> = trace(
            {
                let input_sharding = input_sharding.clone();
                // The traced closure is infallible, so it unwraps.
                move |input: ArrayTracer| {
                    explicit_axes(
                        |input: ArrayTracer| input.cos()?.reduce_sum(&[1], None),
                        input,
                        Some(&["x"]),
                        input_sharding,
                    )
                    .unwrap()
                }
            },
            input_type.clone(),
        )?;
        assert_eq!(
            traced.to_rendered_mlir("main", &ProgramLoweringOptions::new())?,
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2, "y"=2]>
                  func.func @main(%arg0: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) -> (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}]>}) {
                    %0 = sdy.sharding_constraint %arg0 <@mesh, [{"x", ?}, {?}]> : tensor<4x2xf32>
                    %1 = stablehlo.cosine %0 : tensor<4x2xf32>
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                    %2 = stablehlo.reduce(%1 init: %cst) applies stablehlo.add across dimensions = [1] : (tensor<4x2xf32>, tensor<f32>) -> tensor<4xf32>
                    %3 = sdy.sharding_constraint %2 <@mesh, [{?}]> : tensor<4xf32>
                    return %3 : tensor<4xf32>
                  }
                }
            "#},
        );

        // The output has the values of the JAX oracle `explicit_axes(x)`, whether the switch is compiled as one program
        // or executed eagerly. Its type is replicated, because types record no placement over auto mesh axes, while
        // the compiler chooses its runtime placement over them.
        let expected = vec![1.540_302_3_f32, -1.406_139_4, -0.369_981_4, 1.714_072_5];
        let input = Array::from_host_buffer(
            &session,
            input_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes(&[0f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]),
        )?;
        let compiled: CompiledFunction<ArrayType, ArrayType> = compile(
            {
                let input_sharding = input_sharding.clone();
                // The traced closure of `compile` is infallible, so it unwraps.
                move |input: ArrayCompilationTracer| {
                    explicit_axes(
                        |input: ArrayCompilationTracer| input.cos()?.reduce_sum(&[1], None),
                        input,
                        Some(&["x"]),
                        input_sharding,
                    )
                    .unwrap()
                }
            },
            input_type,
            &session,
            CompilationOptions::new(mesh),
        )?;
        let output = compiled.executable().execute(&session, input.clone())?;
        assert_eq!(output.r#type().sharding(), Some(&output_sharding));
        assert_eq!(output.copy_to_host()?.elements::<f32>()?, expected);
        let output =
            explicit_axes(|input: Array| input.cos()?.reduce_sum(&[1], None), input, Some(&["x"]), input_sharding)
                .map_err(ProgramError::from)?;
        assert_eq!(output.r#type().sharding(), Some(&output_sharding));
        assert_eq!(output.copy_to_host()?.elements::<f32>()?, expected);
        Ok(())
    }

    #[test]
    fn test_reshard_operation_lower_explicit_axes_gradient_of_inputs_placed_along_auto_axes() -> Result<(), Error> {
        // A concrete input is placed along the auto axes `x` and `y`, which its type does not record, so the compiled
        // function takes that placement as an input sharding override. The gradient through `explicit_axes` keeps the
        // input's placement, with the values of the JAX oracle `grad explicit_axes`.
        let client = cpu_client(4);
        let session = Session::builder().client(client).build()?;
        let logical_mesh = explicit_mesh()?.with_axis_types(["x", "y"], MeshAxisType::Auto)?;
        let mesh = device_mesh(client, logical_mesh.clone())?;
        let input_placement = sharding(&logical_mesh, &[Some("x"), Some("y")])?;
        let input_type = ArrayType::new_static(DataType::F32, [4, 2]);
        let input = Array::from_host_buffer(
            &session,
            input_type.clone(),
            mesh.clone(),
            Some(input_placement.clone()),
            values_to_bytes(&[0f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]),
        )?;
        let input_sharding = sharding(&logical_mesh, &[Some("x"), None])?;
        let compiled: CompiledFunction<ArrayType, ArrayType> = compile(
            // The traced closure of `compile` is infallible, so it unwraps.
            move |input: ArrayCompilationTracer| {
                let gradient = differentiate_at(input.into_value())
                    .gradient(|input| {
                        let input = ValueProjection::<ArrayType>::into_projected(input)?;
                        let output = explicit_axes(
                            |input| input.cos()?.mul(&input)?.reduce_sum(&[0, 1], None),
                            input,
                            Some(&["x"]),
                            input_sharding.clone(),
                        )?;
                        Ok(output.into_value())
                    })
                    .unwrap();
                ValueProjection::<ArrayType>::into_projected(gradient).unwrap()
            },
            input_type,
            &session,
            CompilationOptions::new(mesh).with_input_shardings(vec![input_placement.clone()]),
        )?;
        let gradient = compiled.executable().execute(&session, input.clone())?;
        assert_eq!(gradient.r#type(), input.r#type());
        assert_eq!(gradient.sharding(), &input_placement);
        let gradient = gradient.copy_to_host_bytes()?;
        let expected = [1.0f32, -0.30116868, -2.2347417, -1.4133525, 2.3735664, 5.078284, 2.6366632, -3.8450038];
        for (actual, expected) in values_from_bytes::<f32>(gradient.as_slice()).iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-5, "expected {expected} but got {actual}");
        }
        Ok(())
    }
}
