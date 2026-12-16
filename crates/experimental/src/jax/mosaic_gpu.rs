//! Tests the native `mosaic_gpu_v2` handler through PJRT, including executable reloads and invalid configurations.

use std::collections::HashSet;
use std::path::Path;
use std::{env, fs};

use pretty_assertions::assert_eq;
use ryft_core::{Array, CustomCall, CustomCallOperation, Typed};
use ryft_kernels::KernelSchedule;
use ryft_mlir::{
    Attribute, Context, DialectHandle, DictionaryAttributeRef, Operation, StringAttributeRef, WalkOrder, WalkResult,
};
use ryft_mosaic::kernels::gpu::{CompiledKernel, Compiler, Options, Target};
use ryft_mosaic::xla::MosaicGpuCustomCallAdapter;
use ryft_pjrt::{
    BufferType, Client, Device, ExecutionDeviceInputs, ExecutionInput, LoadOptions, LoadedExecutable, Program,
};
use ryft_xla::{KernelCustomCallAdapter, LoweringOptions, ProgramLoweringExtension, trace_with_context};
use sha2::{Digest, Sha256};

use crate::kernels::{KernelCase, matmul_tail_case, vector_add_case};
use crate::tests::{TestPlatform, cuda_compute_capability, test_compilation_options, test_for_each_platform};

fn compile(case: &KernelCase, target: &Target) -> (CompiledKernel, CustomCallOperation) {
    let kernel = case.definition.verify().unwrap();
    let compiled = kernel.compile(&Compiler, target, &Options::default(), &KernelSchedule::default()).unwrap();
    let call = MosaicGpuCustomCallAdapter.custom_call(&kernel, &compiled).unwrap();
    (compiled, call)
}

fn program(case: &KernelCase, call: &CustomCallOperation) -> Program {
    let types = case.inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
    let traced = trace_with_context(|_, inputs| CustomCall::custom_call(call, &inputs), types).unwrap();
    let module = traced.to_rendered_mlir("main", &LoweringOptions::new()).unwrap();
    Program::Mlir { bytecode: module.into_bytes() }
}

#[test]
fn test_program() {
    // PJRT parses the enclosing StableHLO as text. Check both binary attributes after that round trip.
    let context = Context::new();
    context.load_dialect(DialectHandle::func().unwrap()).unwrap();
    context.load_dialect(DialectHandle::stable_hlo().unwrap()).unwrap();
    let target = Target::new(9, 0).unwrap();
    for case in [vector_add_case(), matmul_tail_case()] {
        let (compiled, call) = compile(&case, &target);
        let Program::Mlir { bytecode } = program(&case, &call) else { unreachable!() };
        let module = context.parse_module(std::str::from_utf8(&bytecode).unwrap()).unwrap();
        assert_eq!(module.verify(), Ok(true));
        let mut calls = 0;
        module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
            if operation.name().as_str().unwrap() == "stablehlo.custom_call" {
                let config = operation.attribute("backend_config").unwrap().unwrap();
                let config = config.cast::<DictionaryAttributeRef>().unwrap();
                for (name, expected) in [("module", compiled.module()), ("kernel_hash", compiled.hash().as_slice())] {
                    let attribute = config.element_by_name(name).unwrap().unwrap();
                    assert_eq!(attribute.cast::<StringAttributeRef>().unwrap().string().bytes(), expected);
                }
                calls += 1;
            }
            WalkResult::Advance
        });
        assert_eq!(calls, 1);
    }
}

fn on_cuda(mut test: impl FnMut(&Client<'_>, &Device<'_>, &Target)) {
    if env::var("RYFT_PJRT_RUN_MOSAIC_GPU_SEAM_PROBE").as_deref() != Ok("1") {
        return;
    }
    let mut tested = false;
    test_for_each_platform(|_, client, platform| {
        if matches!(platform, TestPlatform::Cuda12 | TestPlatform::Cuda13) {
            let device = client.addressable_devices().unwrap().remove(0);
            let (major, minor) = cuda_compute_capability(&device);
            test(client, &device, &Target::new(major, minor).unwrap());
            tested = true;
        }
    });
    assert!(tested, "Mosaic GPU seam probe requires `ryft-experimental` to be built with a `cuda-*` feature");
}

fn execute(client: &Client<'_>, device: &Device<'_>, executable: &LoadedExecutable<'_>, case: &KernelCase) {
    let dimensions = |array: &Array| {
        array.r#type().static_dimensions().unwrap().into_iter().map(|size| size as u64).collect::<Vec<_>>()
    };
    let inputs = case
        .inputs
        .iter()
        .map(|input| {
            let buffer = client
                .buffer(
                    input.logical_bytes().as_slice(),
                    BufferType::F32,
                    dimensions(input),
                    None,
                    device.clone(),
                    None,
                )
                .unwrap();
            ExecutionInput::from(buffer)
        })
        .collect::<Vec<_>>();
    let devices = executable
        .execute(vec![ExecutionDeviceInputs::from(inputs.as_slice())], vec![], 0, None, None, None, None, &[])
        .unwrap()
        .block_until_ready()
        .unwrap();
    let [result] = devices.as_slice() else { panic!("expected one device") };
    let [output] = result.outputs.as_slice() else { panic!("expected one output") };
    assert_eq!(output.element_type().unwrap(), BufferType::F32);
    assert_eq!(output.dimensions().unwrap(), dimensions(&case.expected));
    let bytes = output.copy_to_host(None).unwrap().r#await().unwrap();
    assert_eq!(bytes.as_slice(), case.expected.logical_bytes().as_slice());
}

/// Both kernels have the same entry name. Count distinct PTX bodies even if a later dump overwrites the first.
fn collect_ptx(directory: &Path, target: &str, kernels: &mut HashSet<String>) {
    for entry in fs::read_dir(directory).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            collect_ptx(&path, target, kernels);
        } else if path.extension().is_some_and(|extension| extension == "ptx") {
            let ptx = fs::read_to_string(&path).unwrap();
            if ptx.contains(target) && ptx.contains(".entry ryft_kernel_mosaic_gpu_kernel(") {
                kernels.insert(ptx);
            }
        }
    }
}

#[test]
fn test_executable_reload_on_cuda() {
    on_cuda(|client, device, target| {
        let options = test_compilation_options();
        let mut kernels = HashSet::new();
        for (index, case) in [vector_add_case(), matmul_tail_case()].into_iter().enumerate() {
            let (_, call) = compile(&case, target);
            let executable = client.compile(&program(&case, &call), &options).unwrap();
            execute(client, device, &executable, &case);
            let serialized = executable.executable().unwrap().serialize().unwrap();
            let reloaded = client
                .deserialize_and_load_executable(serialized.data(), Some(&options), &LoadOptions::default())
                .unwrap();
            execute(client, device, &reloaded, &case);

            if let (Ok(directory), Ok(_)) = (env::var("MOSAIC_GPU_DUMP_TO"), env::var("MOSAIC_GPU_DUMP_PTX")) {
                let (major, minor) = target.compute_capability();
                let target = format!(".target sm_{major}{minor}");
                collect_ptx(Path::new(&directory), &target, &mut kernels);
                assert!(kernels.len() > index, "missing distinct Mosaic GPU kernel for `{target}` in `{directory}`");
            }
        }
    });
}

#[test]
fn test_diagnostics_on_cuda() {
    on_cuda(|client, _, target| {
        let case = vector_add_case();
        let (compiled, valid) = compile(&case, target);

        // Bypass the adapter's validation so each malformed configuration reaches the native handler.
        let compile_error = |module: &[u8], hash: &[u8], barrier: bool| {
            let call = CustomCallOperation::new(valid.target_name(), valid.output_types().to_vec())
                .with_attribute("module", module)
                .with_attribute("kernel_hash", hash)
                .with_attribute("uses_xla_collective_metadata", false)
                .with_attribute("use_custom_barrier", barrier);
            client
                .compile(&program(&case, &call), &test_compilation_options())
                .err()
                .expect("compilation must fail")
                .to_string()
        };
        assert!(
            compile_error(compiled.module(), compiled.hash(), true)
                .contains("Custom barrier is not supported on GPUs.")
        );
        assert!(
            compile_error(compiled.module(), &compiled.hash()[..31], false)
                .contains("Kernel hash size is 31 bytes, expected 32 bytes")
        );

        // A cached valid module must not mask the parse error.
        let invalid = b"not mlir bytecode";
        assert!(compile_error(invalid, &Sha256::digest(invalid), false).contains("Failed to parse Mosaic GPU module"));
    });
}

#[test]
fn test_repeated_compilation_on_cuda() {
    on_cuda(|client, device, target| {
        let case = vector_add_case();
        let (_, call) = compile(&case, target);
        let program = program(&case, &call);
        let options = test_compilation_options();

        // Exercise repeated native executable lifetimes under Compute Sanitizer.
        for _ in 0..8 {
            let executable = client.compile(&program, &options).unwrap();
            execute(client, device, &executable, &case);
        }
    });
}
