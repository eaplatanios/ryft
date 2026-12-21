//! Compare explicit Blackwell bindings and ordinary cuTile against the same interpreter results.
//! The runner registers this test module in its private workspace to reuse the CUDA driver fixture.

use std::env::var_os;
use std::ffi::c_void;
use std::time::Instant;

use pretty_assertions::assert_eq;

use ryft_core::{Array, ArrayType, DataType, Typed, bf16};
use ryft_kernels::{KernelDefinition, KernelSchedule};

use crate::kernels::cutile::{CompiledKernel, Compiler, Options, PtxKernel, Target};
use crate::launchers::tests::TestContext;
use crate::{CudaDevicePointer, CudaKernelLauncher, CudaVersion};

mod attention;
mod matrix;
mod matrix_tests;
mod portable;

/// Targets the same device as the launch fixture.
fn device_target() -> Target {
    let capability = TestContext::new().expect("a Blackwell GPU is required").capability();
    Target::new(capability / 10, capability % 10).unwrap()
}

/// Launches against fresh allocations, poisoning the destination before the first submission. The final
/// synchronization also covers all warm repetitions on the same stream.
fn execute(kernel: &CompiledKernel, inputs: &[Array], output: &Array) -> Array {
    let context = TestContext::new().expect("a Blackwell GPU is required");
    assert_eq!(kernel.artifact().target_architecture().trim_end_matches('a'), format!("sm_{}", context.capability()));
    let mut launcher = CudaKernelLauncher::new(CudaVersion::CUDA_12_0).unwrap();
    let mut buffers = inputs.iter().map(Array::logical_bytes).collect::<Vec<_>>();
    let mut result = output.logical_bytes();
    result.fill(0xff);
    buffers.push(result);

    // SAFETY: The signatures match the CUDA driver API. The current context, host buffers and allocations stay
    // live through both synchronizations. Each device allocation has the exact size of the corresponding array.
    // These definitions use disjoint arrays, one write-only result and no external dependencies.
    unsafe {
        let allocate = context.load::<unsafe extern "C" fn(*mut u64, usize) -> i32>(c"cuMemAlloc_v2");
        let upload = context.load::<unsafe extern "C" fn(u64, *const c_void, usize) -> i32>(c"cuMemcpyHtoD_v2");
        let download = context.load::<unsafe extern "C" fn(*mut c_void, u64, usize) -> i32>(c"cuMemcpyDtoH_v2");
        let wait = context.load::<unsafe extern "C" fn(*mut c_void) -> i32>(c"cuStreamSynchronize");
        let free = context.load::<unsafe extern "C" fn(u64) -> i32>(c"cuMemFree_v2");
        let mut addresses = vec![0; buffers.len()];
        for (address, bytes) in addresses.iter_mut().zip(&buffers) {
            assert_eq!(allocate(address, bytes.len()), 0);
            assert_eq!(upload(*address, bytes.as_ptr().cast(), bytes.len()), 0);
        }
        assert_eq!(wait(std::ptr::null_mut()), 0);

        let arrays = addresses
            .iter()
            .map(|&address| CudaDevicePointer::from_c_api(address as usize as *mut c_void).unwrap())
            .collect::<Vec<_>>();
        let frame = context.frame(kernel, &arrays);
        let stream = context.stream().to_c_api();

        for _ in 0..5 {
            launcher.launch(kernel.artifact(), &frame).unwrap();
        }
        assert_eq!(wait(stream), 0);

        let mut samples = [0; 5];
        for sample in &mut samples {
            let start = Instant::now();
            for _ in 0..100 {
                launcher.launch(kernel.artifact(), &frame).unwrap();
            }
            assert_eq!(wait(stream), 0);
            *sample = start.elapsed().as_nanos() / 100;
        }
        samples.sort_unstable();
        println!("warm submission and execution in ns per launch {samples:?}");

        let result = buffers.last_mut().unwrap();
        assert_eq!(download(result.as_mut_ptr().cast(), *addresses.last().unwrap(), result.len()), 0);
        launcher.shutdown().unwrap();
        for address in addresses {
            assert_eq!(free(address), 0);
        }
        Array::from_logical_bytes(output.r#type().into_owned(), result).unwrap()
    }
}

/// Checks both compilation paths independently against the interpreter. Execute the reconstructed native artifact.
fn compare(
    target: Target,
    definition: KernelDefinition,
    inputs: Vec<Array>,
    bindings: Vec<(PtxKernel, KernelSchedule)>,
) {
    let kernel = definition.verify().unwrap();
    let expected = definition.interpret(inputs.clone(), 1024).unwrap().remove(0);
    let compiler = Compiler::from_env();
    let candidates = bindings.into_iter().map(|(binding, schedule)| (Some(binding), schedule));
    let mut candidates = candidates.chain([(None, KernelSchedule::new())]).enumerate().collect::<Vec<_>>();
    if var_os("RYFT_BLACKWELL_REVERSE").is_some() {
        candidates.reverse();
    }
    for (index, (binding, schedule)) in candidates {
        print!("{} ", if binding.is_some() { format!("PTX candidate {}", index + 1) } else { "Tile IR".into() });
        let mut options = Options::default();
        if let Some(binding) = &binding {
            options = options.with_ptx(binding.clone());
        }

        let compiled = kernel.compile(&compiler, &target, &options, &schedule).unwrap();
        let cubin = compiled.artifact().bytes().to_vec();
        let restored = match binding {
            Some(binding) => CompiledKernel::from_manifest_with_ptx(&kernel, compiled.manifest(), cubin, &binding),
            None => CompiledKernel::from_manifest(&kernel, compiled.manifest(), cubin),
        }
        .unwrap();
        assert_eq!(compiled, restored);

        let actual = execute(&restored, &inputs, &expected);

        // These fixtures round to the same output bits. Count differences to avoid printing thousands of values
        // if a lane is misplaced.
        let bytes = expected.logical_bytes();
        let result = actual.logical_bytes();
        assert_eq!(result.len(), bytes.len());
        let differences = result.iter().zip(&bytes).filter(|(left, right)| left != right).count();
        assert_eq!(differences, 0);
    }
}

/// Fills every dimension with non-constant exactly representable values.
fn data(shape: &[usize], seed: usize) -> Array {
    let count = shape.iter().product();
    let values = (0..count)
        .map(|i| bf16::from_f32((((i * seed + i / 127) % 31) as f32 - 15.0) / 32.0))
        .collect::<Vec<_>>();
    Array::from_elements(ArrayType::new_static(DataType::BF16, shape.to_vec()), &values).unwrap()
}
