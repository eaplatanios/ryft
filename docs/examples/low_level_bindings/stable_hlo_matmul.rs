// ANCHOR: imports
use std::error::Error;

use ryft::mlir::dialects::{func, stable_hlo};
use ryft::mlir::{Block, Context, Operation, Size};
use ryft::pjrt::protos::{CompilationOptions, ExecutableCompilationOptions};
use ryft::pjrt::{
    BufferType, ClientOptions, ExecutionDeviceInputs, ExecutionInput, Program,
    load_cpu_plugin,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn Error>> {
    // Create an MLIR context, which owns the types, attributes and locations
    // of the program. Every MLIR object below borrows it.
    let context = Context::new();
    let location = context.unknown_location();
    let module = context.module(location)?;

    // Declare the types of both matrices and of their product. Their entries
    // arrive only when the program runs.
    let f32_type = context.float32_type();
    let lhs_shape = [Size::Static(2), Size::Static(3)];
    let rhs_shape = [Size::Static(3), Size::Static(2)];
    let result_shape = [Size::Static(2), Size::Static(2)];
    let lhs_type = context.tensor_type(f32_type, &lhs_shape, None, location)?;
    let rhs_type = context.tensor_type(f32_type, &rhs_shape, None, location)?;
    let result_type =
        context.tensor_type(f32_type, &result_shape, None, location)?;

    // Build `main`. Its entry block takes both matrices as arguments, and
    // `dot_general` contracts dimension 1 of the first with dimension 0 of
    // the second, without batch dimensions.
    let arguments = [(lhs_type, location), (rhs_type, location)];
    let mut block = context.block(&arguments);
    let lhs = block.argument(0)?;
    let rhs = block.argument(1)?;
    let dimensions = context.stable_hlo_dot_dimensions(&[], &[], &[1], &[0])?;
    let product = stable_hlo::dot_general(
        lhs,
        rhs,
        dimensions,
        None,
        None,
        result_type,
        location,
    )?;
    let product = block.append_operation(product)?;
    block.append_operation(func::r#return(&[product.result(0)?], location)?)?;
    let attributes = func::FuncAttributes {
        arguments: vec![lhs_type.into(), rhs_type.into()],
        results: vec![result_type.into()],
        ..Default::default()
    };
    let function = func::func("main", attributes, block.try_into()?, location)?;
    module.body()?.append_operation(function)?;

    // Verify the module, print it and serialize it to MLIR bytecode.
    assert!(module.verify()?);
    print!("{module}");
    let program = Program::Mlir { bytecode: module.as_operation()?.bytecode() };

    // Release the module now that the program owns its bytecode.
    drop(module);

    // Release the context once the module that borrowed it is gone.
    drop(context);

    // Load the CPU plugin, which is linked into this program, and create a
    // client, which owns the devices, executables and buffers it creates.
    let plugin = load_cpu_plugin()?;
    plugin.initialize()?;
    let client = plugin.client(ClientOptions::default())?;

    // Compile the program for one device that the compiler chooses.
    let build_options = ExecutableCompilationOptions {
        device_ordinal: -1,
        replica_count: 1,
        partition_count: 1,
        ..Default::default()
    };
    let options = CompilationOptions {
        executable_build_options: Some(build_options),
        ..Default::default()
    };
    let executable = client.compile(&program, &options)?;
    let mut devices = executable.addressable_devices()?.into_iter();
    let device = devices.next().ok_or("no addressable device")?;

    // Copy both matrices in row-major order to the executable's device.
    let lhs = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0].map(f32::to_ne_bytes).concat();
    let rhs = [7.0f32, 8.0, 9.0, 10.0, 11.0, 12.0];
    let rhs = rhs.map(f32::to_ne_bytes).concat();
    let lhs = client.buffer(
        lhs.as_slice(),
        BufferType::F32,
        [2, 3],
        None,
        device.clone(),
        None,
    )?;
    let rhs = client.buffer(
        rhs.as_slice(),
        BufferType::F32,
        [3, 2],
        None,
        device,
        None,
    )?;

    // Run the executable with one list of inputs for its one device, in the
    // order of the arguments of `main`, and wait for the whole execution.
    let inputs = [ExecutionInput::from(lhs), ExecutionInput::from(rhs)];
    let device_inputs = vec![ExecutionDeviceInputs::from(&inputs[..])];
    let execution = executable.execute(
        device_inputs,
        Vec::new(),
        0,
        None,
        None,
        None,
        None,
        &[],
    )?;
    let outputs = execution.block_until_ready()?;
    let [device_outputs] = outputs.as_slice() else {
        return Err("expected outputs from one device".into());
    };
    let [product] = device_outputs.outputs.as_slice() else {
        return Err("expected one output matrix".into());
    };

    // Copy the product to host memory, wait for the copy and check it.
    assert_eq!(product.dimensions()?, &[2, 2]);
    let bytes = product.copy_to_host(None)?.r#await()?;
    let (chunks, remainder) = bytes.as_chunks::<4>();
    assert!(remainder.is_empty());
    let entries = chunks.iter().copied().map(f32::from_ne_bytes);
    let entries = entries.collect::<Vec<_>>();
    assert_eq!(entries, [58.0, 64.0, 139.0, 154.0]);
    println!("product = {entries:?}");

    Ok(())
}
// ANCHOR_END: main
