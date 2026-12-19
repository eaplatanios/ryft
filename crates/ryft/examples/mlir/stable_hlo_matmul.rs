//! Builds the StableHLO `dot_general` operation for a `2 × 3` matrix and a `3 × 2` matrix with [`ryft::mlir`], then
//! uses [`ryft::pjrt`] to compile the module, run it on the CPU and check the four entries of the result on the host.
//! A call to [`Dot::dot`](ryft::Dot::dot) with matrix multiplication dimensions reaches the same operation through
//! `ryft-xla`, which also manages the native resources that this program handles itself. The MLIR context must
//! outlive every object built from it until the module is serialized, and the PJRT client must outlive its
//! executable and buffers.
//!
//! ```sh
//! cargo run -p ryft --example mlir_stable_hlo_matmul
//! ```
//!
//! To run on CUDA 13, enable the `cuda-13` feature on `ryft` and replace [`load_cpu_plugin`]
//! with `load_cuda_13_plugin`.

use std::error::Error;
use std::sync::Arc;

use ryft::mlir::{Block, Context, Operation, Size, dialects};
use ryft::pjrt::protos::{CompilationOptions, ExecutableCompilationOptions, Precision};
use ryft::pjrt::{BufferType, ClientOptions, ExecutionDeviceInputs, ExecutionInput, Program, load_cpu_plugin};

/// Builds a typed matrix product, compiles it for one device, and checks its output on the host.
fn main() -> Result<(), Box<dyn Error>> {
    // MLIR types and locations belong to a context. Keep it alive until we have serialized the module.
    let context = Context::new();
    let location = context.unknown_location();
    let module = context.module(location)?;
    let f32_type = context.float32_type();

    // Shapes and element types are enough to build the program. The matrix entries arrive at execution time.
    let lhs_type = context.tensor_type(f32_type, &[Size::Static(2), Size::Static(3)], None, location)?;
    let rhs_type = context.tensor_type(f32_type, &[Size::Static(3), Size::Static(2)], None, location)?;
    let result_type = context.tensor_type(f32_type, &[Size::Static(2), Size::Static(2)], None, location)?;

    // The entry block's arguments stand for the two inputs to `main`. Feeding them to `dot_general` records
    // the data flow that Ryft would trace from a call to `dot` with matrix multiplication dimensions.
    module.body()?.append_operation({
        let mut block = context.block(&[(lhs_type, location), (rhs_type, location)]);
        let lhs = block.argument(0)?;
        let rhs = block.argument(1)?;

        // The first two lists are empty because there are no batch axes. Contracting axis 1 of the left matrix
        // with axis 0 of the right sums over three products and leaves a row and a column index.
        let matmul = block.append_operation(dialects::stable_hlo::dot_general(
            lhs,
            rhs,
            context.stable_hlo_dot_dimensions(&[], &[], &[1], &[0])?,
            None,
            None,
            result_type,
            location,
        )?)?;
        block.append_operation(dialects::func::r#return(&[matmul.result(0)?], location)?)?;
        dialects::func::func(
            "main",
            dialects::func::FuncAttributes {
                arguments: vec![lhs_type.into(), rhs_type.into()],
                results: vec![result_type.into()],
                ..Default::default()
            },
            block.try_into()?,
            location,
        )?
    })?;

    // Verify the operation types and structure before handing the module to PJRT as MLIR bytecode.
    assert!(module.verify()?);
    let program = Program::Mlir { bytecode: module.as_operation()?.bytecode() };

    // One replica and one partition place the entire computation on a single device.
    let plugin = load_cpu_plugin()?;
    let client = plugin.client(ClientOptions::default())?;
    let executable = client.compile(
        &program,
        &CompilationOptions {
            executable_build_options: Some(ExecutableCompilationOptions {
                device_ordinal: -1,
                replica_count: 1,
                partition_count: 1,
                ..Default::default()
            }),
            matrix_unit_operand_precision: Precision::Default as i32,
            ..Default::default()
        },
    )?;
    let device = executable.addressable_devices()?.into_iter().next().ok_or("no addressable device")?;

    // Fill the buffers in row-major order with the shapes declared by the entry block.
    let lhs = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let rhs = [7.0f32, 8.0, 9.0, 10.0, 11.0, 12.0];
    let lhs_bytes = lhs.iter().flat_map(|value| value.to_ne_bytes()).collect::<Vec<_>>();
    let rhs_bytes = rhs.iter().flat_map(|value| value.to_ne_bytes()).collect::<Vec<_>>();
    let lhs_buffer = client.buffer(lhs_bytes.as_slice(), BufferType::F32, [2, 3], None, device.clone(), None)?;
    let rhs_buffer = client.buffer(rhs_bytes.as_slice(), BufferType::F32, [3, 2], None, device, None)?;

    // Each device receives one list of inputs in function order. With donation disabled, the executable must
    // preserve the contents of both input buffers.
    let inputs = [
        ExecutionInput { buffer: Arc::new(lhs_buffer), donatable: false },
        ExecutionInput { buffer: Arc::new(rhs_buffer), donatable: false },
    ];
    let inputs = vec![ExecutionDeviceInputs { inputs: &inputs, ..Default::default() }];

    // Dispatch is asynchronous. Wait for the device and then for the copy back to host memory.
    let execution = executable.execute(inputs, Vec::new(), 0, None, None, None, None, &[])?;
    let results = execution.block_until_ready()?;
    let [device_outputs] = results.as_slice() else {
        return Err("expected outputs from one device".into());
    };
    let [output] = device_outputs.outputs.as_slice() else {
        return Err("expected one output matrix".into());
    };
    let bytes = output.copy_to_host(None)?.r#await()?;
    let (elements, remainder) = bytes.as_chunks::<{ size_of::<f32>() }>();
    assert!(remainder.is_empty());

    // The first entry is the dot product of the first row and first column, 1 × 7 + 2 × 9 + 3 × 11 = 58.
    let output = elements.iter().copied().map(f32::from_ne_bytes).collect::<Vec<_>>();
    assert_eq!(output, [58.0, 64.0, 139.0, 154.0]);
    Ok(())
}
