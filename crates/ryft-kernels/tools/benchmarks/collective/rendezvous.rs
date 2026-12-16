//! Compile a direct peer read and its host references for the two-process CUDA probe.

use std::path::PathBuf;
use std::{env, fs};

use serde_json::json;

use ryft_core::{Array, ArrayType, DataType};
use ryft_cuda::kernels::cutile::{CompiledPeerKernel, Compiler, Target};
use ryft_cuda::{CudaKernelParameterType, CudaScalarType};
use ryft_kernels::{KernelSchedule, PeerBinding, PeerKernel};
use ryft_macros::kernel;

const LENGTH: usize = 128;

/// Keep both input allocations immutable from upload completion until the last remote read completes.
#[kernel(crate = "ryft_kernels")]
fn difference(
    #[input(data_type = F32, rank = 1)] local: &Array,
    #[input(peer = local)] remote: &Array,
    #[output(data_type = F32, shape = [local.shape()[0]])] result: &mut Array,
) {
    result.store(local.load() - remote.load());
}

/// Give both ranks distinct data each time. Neither an old input nor a previous result can pass the next check.
fn generations(program: &PeerKernel) -> Vec<serde_json::Value> {
    (1..=3)
        .map(|generation| {
            let inputs =
                [0, 1].map(|rank| (0..LENGTH).map(|i| (generation * (rank + 3) * (i + 1)) as f32).collect::<Vec<_>>());
            let [first, second] = inputs.each_ref().map(|values| [Array::vector(values.clone()).unwrap()]);
            let results = program.interpret([&first, &second], 1).unwrap();
            let outputs = results.map(|rank| rank[0].elements::<f32>().unwrap());
            for (i, (&a, &b)) in outputs[0].iter().zip(&outputs[1]).enumerate() {
                assert_eq!(b, (generation * (i + 1)) as f32);
                assert_eq!(a, -b);
            }
            json!({ "inputs": inputs, "outputs": outputs })
        })
        .collect()
}

#[test]
fn test_generations() {
    let program = difference::definition(&ArrayType::new_static(DataType::F32, [LENGTH])).unwrap();
    assert_eq!(program.peers(), &[PeerBinding::Input { parameter: 1, source: 0 }]);
    assert_eq!(generations(&program).len(), 3);
}

#[test]
#[ignore = "requires CUDA 13.5 and a private rendezvous directory"]
fn test_compile_rendezvous() {
    let directory = PathBuf::from(env::var_os("RYFT_RENDEZVOUS_DIRECTORY").unwrap());
    let program = difference::definition(&ArrayType::new_static(DataType::F32, [LENGTH])).unwrap();
    let compiled = Compiler::from_env()
        .compile_peer(&program, Target::new(10, 0).unwrap(), &KernelSchedule::default())
        .unwrap();
    let restored =
        CompiledPeerKernel::from_manifest(&program, compiled.manifest(), compiled.artifact().bytes().to_vec()).unwrap();

    // The probe binds exactly three contiguous vectors in declaration order. Fail closed on an ABI change.
    let artifact = restored.artifact();
    let scalar = CudaKernelParameterType::Scalar(CudaScalarType::I32);
    assert_eq!(program.peers(), &[PeerBinding::Input { parameter: 1, source: 0 }]);
    assert_eq!(artifact.abi().parameters(), [CudaKernelParameterType::DevicePointer, scalar, scalar].repeat(3));
    let dimensions = artifact.launch_dimensions();
    assert_eq!(dimensions.grid(), [1; 3]);

    let fixture = json!({
        "symbol": artifact.symbol(), "length": LENGTH, "block": dimensions.block(),
        "shared_bytes": dimensions.dynamic_shared_memory_bytes(), "generations": generations(&program),
    });
    fs::write(directory.join("kernel.cubin"), artifact.bytes()).unwrap();
    fs::write(directory.join("fixture.json"), serde_json::to_vec(&fixture).unwrap()).unwrap();
}
