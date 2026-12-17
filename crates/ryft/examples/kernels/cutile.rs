//! Runs one vector operation in the host interpreter and on an NVIDIA GPU through XLA.
//!
//! The [`kernel`] macro produces a portable [`KernelDefinition`](ryft::kernels::KernelDefinition). Its parameters
//! describe the arrays the kernel can read and write. The same definition serves two purposes.
//!
//!   1. The interpreter runs it on host arrays to produce the expected result.
//!   2. A [`KernelCompilerBinding`] tells XLA how to compile it for the GPU. The cuTile compiler produces device
//!      code and [`CuTileCustomCallAdapter`] packages it as an XLA custom call for the CUDA runtime to launch.
//!
//! Use a GPU supported by [`Target`], the corresponding CUDA PJRT plugin and `tileiras` from CUDA 13.3 or newer
//! with the matching `ptxas` and `libnvvm`. Set `RYFT_CUTILE_TILEIRAS` to the path of that `tileiras`.
//!
//! ```sh
//! RYFT_CUTILE_TILEIRAS=/path/to/tileiras cargo run -p ryft --features cutile,cuda-13 --example kernels_cutile
//! ```

use std::error::Error;
use std::path::PathBuf;

use ryft::cuda::kernels::cutile::{Compiler, Options as CuTileOptions, Target};
use ryft::cuda::xla::CuTileCustomCallAdapter;
use ryft::kernels::{KernelCallContext, KernelSchedule};
use ryft::pjrt::Value as PjrtValue;
use ryft::xla::{
    CompilationOptions, FromPjrt, KernelCompilerBinding, PlacementOptions, Platform, Session, Type, Value,
};
use ryft::{Array, ArrayType, CompilationTracer, DataType, Device, DeviceMesh, LogicalMesh, StagedFunction, kernel};

/// Computes `2 * x + y` for two vectors. The input attributes require rank-1 `F32` arrays. The `requires` clause
/// checks their lengths when Ryft specializes the kernel, and the output takes its length from `x`.
#[kernel(requires = x.shape()[0] == y.shape()[0])]
fn scaled_add(
    #[input(data_type = F32, rank = 1)] x: &Array,
    #[input(data_type = F32, rank = 1)] y: &Array,
    #[output(data_type = F32, shape = [x.shape()[0]])] output: &mut Array,
) {
    output.store(x.load() * 2.0f32 + y.load());
}

/// Compiles the same operation for the first addressable GPU and checks every element against the interpreter.
fn main() -> Result<(), Box<dyn Error>> {
    let r#type = ArrayType::new_static(DataType::F32, [8]);
    let x = Array::from_elements(r#type.clone(), &[0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])?;
    let y = Array::from_elements(r#type.clone(), &[10.0f32; 8])?;

    // The generated function returns the array written by `output.store`. Calling it with host arrays runs the
    // interpreter, so we can check the expected progression from 10 to 24 before setting up CUDA.
    let expected = scaled_add(&x, &y)?;
    println!("host interpreter: {expected}");

    // The session owns the execution context. The mesh names the device that will hold these two inputs.
    let client = Platform::Cuda.client(None)?;
    let session = Session::builder().client(client).build()?;

    let device = client.addressable_devices()?.into_iter().next().ok_or("no addressable CUDA device")?;
    let mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![Device::from_pjrt(&device)?])?;

    // cuTile targets a specific compute capability. Read it from the device chosen for the mesh so the generated
    // code and the buffers it operates on belong to the same GPU.
    let PjrtValue::String(capability) = device.attribute("compute_capability")? else {
        return Err("the device does not report its compute capability".into());
    };
    let (major, minor) = capability.split_once('.').ok_or("malformed compute capability")?;
    let tileiras = PathBuf::from(std::env::var_os("RYFT_CUTILE_TILEIRAS").ok_or("`RYFT_CUTILE_TILEIRAS` is not set")?);
    let binding = KernelCompilerBinding::new(
        Compiler::new(tileiras),
        Target::new(major.parse()?, minor.parse()?)?,
        CuTileOptions::default(),
        KernelSchedule::default(),
        CuTileCustomCallAdapter,
        // Limit on the work of the verifier that checks the kernel before it is compiled.
        1024,
    )?;

    // Specialize the kernel for the input types. During staging, `inputs` contains tracers so `call_kernel`
    // records a call in the program. The executable can later take different values with these same types.
    let definition = scaled_add::definition(&r#type, &r#type)?;
    let staged = StagedFunction::<Session, Vec<Type>, Vec<Type>>::stage(
        |_, _, inputs: Vec<CompilationTracer<Session>>| Ok(inputs[0].context().call_kernel(&definition, &inputs)?),
        vec![],
        definition.operation().input_types(),
        CompilationOptions::new(mesh).with_kernel_compiler_binding(binding),
    )?;

    // Lowering uses the binding to replace the kernel call with a CUDA custom call. XLA then compiles the
    // enclosing program, including the code that passes device buffers to the call.
    let compiled = staged.lower(&session)?.compile(&session)?;

    // `place` transfers both arrays to the session's default device and preserves their order. The executable
    // takes array IR values, so wrap each device array in the corresponding variant.
    let inputs = session.place([x, y], PlacementOptions::default())?;
    let inputs = inputs.into_iter().map(Value::Array).collect();
    let outputs = compiled.executable().execute(&session, inputs)?;
    let [Value::Array(output)] = outputs.as_slice() else {
        return Err("expected one kernel output array".into());
    };

    // Reading the output on the host waits for the kernel to finish before we compare it with the interpreter.
    let output = output.copy_to_host()?;
    println!("cuTile on CUDA:   {output}");

    assert_eq!(output, expected);
    println!("The GPU kernel matches the host interpreter.");
    Ok(())
}
