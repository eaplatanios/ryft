//! Runs a kernel written with the [`kernel`] macro on an NVIDIA GPU, compiled with cuTile and called from an XLA
//! program.
//!
//! A kernel is a function that runs natively on a device and reads and writes its array parameters in place. The
//! [`kernel`] macro turns a Rust function into a portable [`KernelDefinition`](ryft::kernels::KernelDefinition), which
//! does not depend on any backend. This example runs one definition in two ways:
//!
//!   1. On the host, with the reference interpreter of `ryft-kernels`, which provides the expected result.
//!   2. On the GPU, inside an XLA program, where the cuTile compiler of `ryft-cuda` turns it into a CUDA kernel.
//!
//! `ryft-xla` knows nothing about CUDA kernels. Everything that is specific to them comes from `ryft-cuda` (i.e., the
//! compiler, the adapter that turns its output into an XLA custom call, and the runtime that launches the kernel).
//!
//! The GPU run requires a supported NVIDIA GPU target (i.e., `sm_80` through `sm_121`, such as `sm_121` on the DGX
//! Spark), a CUDA 12.0 or newer PJRT plugin, and `tileiras` (CUDA 13.3 or newer) with the `ptxas` and `libnvvm` of its
//! installation. Set `RYFT_CUTILE_TILEIRAS` to the path of that `tileiras`.
//!
//! ```sh
//! RYFT_CUTILE_TILEIRAS=/path/to/tileiras cargo run -p ryft --features cutile,cuda-13 --example cutile_kernel
//! ```

use std::error::Error;
use std::path::PathBuf;

use ryft::cuda::kernels::cutile::{Compiler, Options as CuTileOptions, Target};
use ryft::cuda::xla::CuTileCustomCallAdapter;
use ryft::kernels::KernelSchedule;
use ryft::pjrt::Value as PjrtValue;
use ryft::xla::{
    Array as XlaArray, CompilationOptions, FromPjrt, KernelCompilerBinding, Platform, RuntimeExtensions, Session, Type,
    Value, stage_kernel,
};
use ryft::{
    Array, ArrayType, CompilationTracer, DataType, Device, DeviceMesh, LogicalMesh, MeshAxis, MeshAxisType,
    StagedFunction, kernel,
};

/// Computes `a * x + y` over two vectors of the same size. The attributes declare the data type and the rank of each
/// input and the shape of the output in terms of the inputs. The body loads the inputs, computes with ordinary array
/// operations, and stores the result into the output.
#[kernel(requires = x.shape()[0] == y.shape()[0])]
fn scaled_add(
    #[input(data_type = F32, rank = 1)] x: &Array,
    #[input(data_type = F32, rank = 1)] y: &Array,
    #[output(data_type = F32, shape = [x.shape()[0]])] output: &mut Array,
) {
    output.store(x.load() * 2.0f32 + y.load());
}

fn main() -> Result<(), Box<dyn Error>> {
    let r#type = ArrayType::new_static(DataType::F32, [8]);
    let x = Array::from_elements(r#type.clone(), &[0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])?;
    let y = Array::from_elements(r#type.clone(), &[10.0f32; 8])?;

    // Step 1. Call the kernel on host arrays. The macro generates a function with the name of the kernel that takes
    // the inputs and returns the output, and for host arrays it runs the reference interpreter. No GPU is involved.
    let expected = scaled_add(&x, &y)?;
    println!("host interpreter: {expected}");

    // Step 2. Create a session on the CUDA platform. A session installs no kernel runtime by default, so the runtime
    // that launches CUDA kernels is added to its runtime extensions from `ryft-cuda`.
    let client = Platform::Cuda.client(None)?;

    // SAFETY: This session runs only the local cuTile compiler's `scaled_add` program. The example controls its
    // inputs and device context through session teardown and never starts graph capture.
    let provider = unsafe { ryft::cuda::xla::runtime_provider() };
    let extensions = RuntimeExtensions::new().with_provider(provider)?;
    let session = Session::builder().client(client).runtime_extensions(extensions).build()?;

    // The kernel runs on the first GPU, which the program refers to through a mesh of one device.
    let device = client.addressable_devices()?.remove(0);
    let mesh = DeviceMesh::new(
        LogicalMesh::new(vec![MeshAxis::new("device", 1, MeshAxisType::Auto)?])?,
        vec![Device::from_pjrt(&device)?],
    )?;

    // Step 3. Select the compiler for the kernels of the program. A binding pairs a compiler (with its target, options,
    // and schedule) with the adapter that converts the compiler output into an XLA custom call. cuTile compiles
    // for one compute capability, which is that of the device here.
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

    // Step 4. Stage a program that calls the kernel. The macro also generates `scaled_add::definition`, which builds
    // the definition of the kernel for concrete input types, and `stage_kernel` adds a call of that definition to the
    // program being staged. The compilation options carry the mesh and the compiler binding.
    let definition = scaled_add::definition(&r#type, &r#type)?;
    let staged = StagedFunction::<Session, Vec<Type>, Vec<Type>>::stage(
        |_, _, inputs: Vec<CompilationTracer<Session>>| Ok(stage_kernel(inputs[0].context(), &definition, &inputs)?),
        vec![],
        definition.operation().input_types(),
        CompilationOptions::new(mesh).with_kernel_compiler_binding(binding),
    )?;

    // Step 5. Lower and compile the program. Lowering compiles the kernel with cuTile and replaces its call with a
    // custom call that carries the compiled kernel, and compilation hands the resulting program to XLA.
    let compiled = staged.lower(&session)?.compile(&session)?;

    // Step 6. Upload the inputs, execute the program on the GPU, and read the output back.
    let upload = |array: &Array| {
        XlaArray::from_host_buffer(&session, r#type.clone(), None, None, array.storage_bytes().to_vec())
    };
    let inputs = vec![Value::Array(upload(&x)?), Value::Array(upload(&y)?)];
    let outputs = compiled.executable().execute(&session, inputs)?;
    let Value::Array(output) = &outputs[0] else {
        return Err("the kernel output is not an array".into());
    };
    let output = output.copy_to_host()?;
    println!("cuTile on CUDA:   {output}");

    assert_eq!(output, expected);
    println!("The GPU kernel matches the host interpreter.");
    Ok(())
}
