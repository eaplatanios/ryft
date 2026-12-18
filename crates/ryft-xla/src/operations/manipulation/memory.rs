use ryft_core::{ArrayType, TransferToMemoryOperation};
use ryft_mlir::ValueRef;

use crate::lowering::types::MemoryLoweringExtension;
use crate::{Error, LowerableOperation, LoweringContext, ProgramLoweringOperation};

impl LowerableOperation for TransferToMemoryOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = (input_types, output_types);
        self.destination().lower_transfer(
            input_values,
            &mut context.block(),
            context.mlir_context(),
            context.location(),
        )
    }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{DataType, Memory, Placeholder, Sharding, TransferToMemory, Typed};

    use crate::lowering::tests::{ProgramBuilder, test_vector_type};
    use crate::operations::Operation;
    use crate::sessions::tests::domain_mesh;
    use crate::tests::{cpu_client, execution_client, values_from_bytes, values_to_bytes};
    use crate::{
        Array, ArrayConstant, ArrayShard, ArrayTracer, CompilationOptions, CompiledFunction, Constant, LoweringOptions,
        ProgramLoweringExtension, Session, compile, trace_with_context,
    };

    use super::*;

    #[test]
    fn test_transfer_to_memory_operation_lower() -> Result<(), Error> {
        // A round trip to host memory and back, surrounded by computation, lowers to one `annotate_device_placement`
        // custom call per transfer, carrying the destination kind in the `_xla_buffer_placement` frontend attribute.
        // This includes the transfer back to device memory, which looks like an identity but which `HostOffloader`
        // needs to see. JAX 0.12.0.1 elides both transfers when lowering for CPU. To reproduce both calls on a CPU
        // machine, lower for TPU. The multiplications keep JAX from folding transfers at the function boundary into
        // `mhlo.memory_kind` attributes.
        //
        // ```python
        // import jax
        // import jax.numpy as jnp
        //
        // def round_trip(x):
        //     on_host = jax.device_put(x * x, jax.memory.Space.Host)
        //     back = jax.device_put(on_host, jax.memory.Space.Device)
        //     return back * back
        //
        // traced = jax.jit(round_trip).trace(jnp.zeros((4,), jnp.float32))
        // print(traced.lower(lowering_platforms=("tpu",)).as_text())
        // ```
        let program = trace_with_context(
            |_, x: ArrayTracer| {
                let y = x.clone() * x;
                let on_host = y.transfer_to_memory(Memory::Host { pinned: true })?;
                let back = on_host.transfer_to_memory(Memory::Device)?;
                Ok(back.clone() * back)
            },
            test_vector_type(4),
        )?;
        assert_eq!(
            program.to_rendered_mlir("main", &LoweringOptions::new())?,
            indoc! {r#"
            module {
              func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                %0 = stablehlo.multiply %arg0, %arg0 : tensor<4xf32>
                %1 = stablehlo.custom_call @annotate_device_placement(%0) {backend_config = "", has_side_effect = true, mhlo.frontend_attributes = {_xla_buffer_placement = "pinned_host"}} : (tensor<4xf32>) -> tensor<4xf32>
                %2 = stablehlo.custom_call @annotate_device_placement(%1) {backend_config = "", has_side_effect = true, mhlo.frontend_attributes = {_xla_buffer_placement = "device"}} : (tensor<4xf32>) -> tensor<4xf32>
                %3 = stablehlo.multiply %2, %2 : tensor<4xf32>
                return %3 : tensor<4xf32>
              }
            }
        "#},
        );
        Ok(())
    }

    #[test]
    fn test_transfer_to_memory_operation_lower_pullback() -> Result<(), Error> {
        // The pullback of a transfer moves the cotangent back to the input's source memory, which is the default
        // device space here, so it lowers to an `annotate_device_placement` custom call targeting `device`.
        let program = trace_with_context(
            |_, x: ArrayTracer| x.transfer_to_memory(Memory::Host { pinned: true }),
            ArrayType::scalar(DataType::F64),
        )?;
        let pullback = program.transpose()?;
        assert_eq!(
            pullback.to_rendered_mlir("main", &LoweringOptions::new())?,
            indoc! {r#"
            module {
              func.func @main(%arg0: tensor<f64> {mhlo.memory_kind = "pinned_host"}) -> tensor<f64> {
                %0 = stablehlo.custom_call @annotate_device_placement(%arg0) {backend_config = "", has_side_effect = true, mhlo.frontend_attributes = {_xla_buffer_placement = "device"}} : (tensor<f64>) -> tensor<f64>
                return %0 : tensor<f64>
              }
            }
        "#},
        );
        Ok(())
    }

    #[test]
    fn test_transfer_to_memory_operation_lower_round_trip() -> Result<(), Error> {
        let client = execution_client();
        let devices = client.addressable_devices()?;
        let device = &devices[0];
        let device_kind = device.default_memory()?.kind()?.into_owned();
        let device_id = device.id()?;
        let mesh = domain_mesh(client, "x", 1);
        let engine = Session::builder().client(client).build()?;
        let input_type = ArrayType::new_static(DataType::I64, [4])
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))?;

        for (memory, memory_kind) in
            [(Memory::Host { pinned: true }, "pinned_host"), (Memory::Host { pinned: false }, "unpinned_host")]
        {
            let kinds = device
                .addressable_memories()?
                .iter()
                .map(|memory| memory.kind().map(|kind| kind.into_owned()))
                .collect::<Result<Vec<_>, _>>()?;
            let available = kinds.iter().any(|kind| kind == memory_kind);
            assert!(available, "execution device does not expose required memory kind `{memory_kind}`");
            let values = [i64::MIN, i64::MAX, 9_007_199_254_740_993, -9_007_199_254_740_993];
            let source = Array::from_host_buffer(
                &engine,
                input_type.clone(),
                mesh.clone(),
                None,
                values_to_bytes(&values).as_slice(),
            )?;

            // A transfer whose value stays inside the program needs no boundary in host memory, so it round trips on
            // every platform. The traced closure of `compile` is infallible, so it unwraps.
            let round_trip: CompiledFunction<ArrayType, ArrayType> = compile(
                |input| input.transfer_to_memory(memory).unwrap().transfer_to_memory(Memory::Device).unwrap(),
                input_type.clone(),
                &engine,
                CompilationOptions::new(mesh.clone()),
            )?;
            let output = round_trip.executable().execute(&engine, source)?;
            assert_eq!(output.r#type().as_ref(), &input_type);

            // The single-device output holds its one shard in this process.
            let buffer = output.device_shard(device_id).and_then(ArrayShard::buffer).unwrap();
            assert_eq!(buffer.memory()?.kind()?, device_kind);
            assert_eq!(values_from_bytes::<i64>(buffer.copy_to_host(None)?.r#await()?.as_slice()), values);
        }

        Ok(())
    }

    #[test]
    fn test_transfer_to_memory_operation_lower_host_boundaries() -> Result<(), Error> {
        let client = cpu_client(1);
        let devices = client.addressable_devices()?;
        let device = &devices[0];
        let device_kind = device.default_memory()?.kind()?.into_owned();
        let device_id = device.id()?;
        let mesh = domain_mesh(client, "x", 1);
        let engine = Session::builder().client(client).build()?;
        let input_type = ArrayType::new_static(DataType::I64, [4])
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))?;
        let values = [i64::MIN, i64::MAX, 9_007_199_254_740_993, -9_007_199_254_740_993];
        let source =
            Array::from_host_buffer(&engine, input_type.clone(), mesh.clone(), None, values_to_bytes(&values))?;

        for (memory, memory_kind) in
            [(Memory::Host { pinned: true }, "pinned_host"), (Memory::Host { pinned: false }, "unpinned_host")]
        {
            let host_type = input_type.clone().with_memory(memory);

            // A compiled host output must occupy the requested host memory, not just carry host metadata on a device
            // buffer. The traced closure of `compile` is infallible, so it unwraps.
            let to_host: CompiledFunction<ArrayType, ArrayType> = compile(
                |input| input.transfer_to_memory(memory).unwrap(),
                input_type.clone(),
                &engine,
                CompilationOptions::new(mesh.clone()),
            )?;
            let host = to_host.executable().execute(&engine, source.clone())?;
            assert_eq!(host.r#type().as_ref(), &host_type);

            // The single-device output holds its one shard in this process.
            let buffer = host.device_shard(device_id).and_then(ArrayShard::buffer).unwrap();
            assert_eq!(buffer.memory()?.kind()?, memory_kind);
            assert_eq!(values_from_bytes::<i64>(buffer.copy_to_host(None)?.r#await()?.as_slice()), values);

            // Host placement survives an identity executable boundary, even without a transfer instruction.
            let identity: CompiledFunction<ArrayType, ArrayType> =
                compile(|input| input, host_type.clone(), &engine, CompilationOptions::new(mesh.clone()))?;
            let host = identity.executable().execute(&engine, host)?;
            assert_eq!(host.r#type().as_ref(), &host_type);

            // The single-device output holds its one shard in this process.
            let buffer = host.device_shard(device_id).and_then(ArrayShard::buffer).unwrap();
            assert_eq!(buffer.memory()?.kind()?, memory_kind);
            assert_eq!(values_from_bytes::<i64>(buffer.copy_to_host(None)?.r#await()?.as_slice()), values);

            // The host input signature must permit a real host input to return to device memory.
            // The traced closure of `compile` is infallible, so it unwraps.
            let to_device: CompiledFunction<ArrayType, ArrayType> = compile(
                |input| input.transfer_to_memory(Memory::Device).unwrap(),
                host_type,
                &engine,
                CompilationOptions::new(mesh.clone()),
            )?;
            let output = to_device.executable().execute(&engine, host)?;
            assert_eq!(output.r#type().as_ref(), &input_type);

            // The single-device output holds its one shard in this process.
            let buffer = output.device_shard(device_id).and_then(ArrayShard::buffer).unwrap();
            assert_eq!(buffer.memory()?.kind()?, device_kind);
            assert_eq!(values_from_bytes::<i64>(buffer.copy_to_host(None)?.r#await()?.as_slice()), values);
        }

        Ok(())
    }

    #[test]
    fn test_transfer_to_memory_operation_lower_signature_placement() -> Result<(), Error> {
        // A host identity has no transfer instruction, so only its signature can communicate physical placement.
        for (memory, kind) in
            [(Memory::Host { pinned: true }, "pinned_host"), (Memory::Host { pinned: false }, "unpinned_host")]
        {
            let input_type = ArrayType::new_static(DataType::I64, [2]);
            let mut builder = ProgramBuilder::new();
            let input = builder.add_input(input_type.clone().with_memory(memory));
            let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
                vec![input],
                vec![Placeholder],
                vec![Placeholder],
            )?;
            let expected = indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<2xi64> {mhlo.memory_kind = "KIND"}) -> (tensor<2xi64> {mhlo.memory_kind = "KIND"}) {
                    return %arg0 : tensor<2xi64>
                  }
                }
            "#}.replace("KIND", kind);
            let program = program.into_unprojected::<Constant, Operation>()?;
            assert_eq!(program.to_rendered_mlir("main", &LoweringOptions::new())?, expected);

            // An explicit transfer isolates the output check because the input stays in device memory.
            let to_host = trace_with_context(|_, input: ArrayTracer| input.transfer_to_memory(memory), input_type)?;
            let expected_to_host = to_host.to_rendered_mlir("main", &LoweringOptions::new())?;
            for platform in ["cuda", "rocm", "custom-plugin"] {
                let options = LoweringOptions::new().with_target_platform(Some(platform));
                assert_eq!(program.to_rendered_mlir("main", &options)?, expected);
                assert_eq!(to_host.to_rendered_mlir("main", &options)?, expected_to_host);
            }
        }

        Ok(())
    }
}
