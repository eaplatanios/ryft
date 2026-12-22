//! Chooses a tile size for a matrix product on one NVIDIA GPU. The ordinary XLA product can also win.
//!
//! Use a GPU supported by [`Target`], the CUDA PJRT plugin and `tileiras` from CUDA 13.3 or newer with the matching
//! `ptxas` and `libnvvm`. Set `RYFT_COMPILATION_CACHE_DIR` to a private directory to reuse measurements across runs.
//!
//! ```sh
//! export RYFT_CUTILE_TILEIRAS=/path/to/tileiras
//! cargo run --release -p ryft --no-default-features --features cutile,cuda-13 --example kernels_tile_sizes
//! ```

use std::error::Error;
use std::iter::once;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use ryft::cuda::kernels::cutile::{Compiler, Options, Target};
use ryft::cuda::xla::{CuTileCustomCallAdapter, DeviceExtension};
use ryft::kernels::{DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS, KernelCatalog, KernelNumerics, KernelSchedule};
use ryft::xla::{
    CompilationOptions, FromPjrt, KernelCompilerBinding, KernelRegion, KernelSelectionOptions, KernelTuner,
    KernelTuningBudget, Platform, Session,
};
use ryft::{
    Array, ArrayType, DataType, Device, DeviceMesh, Dot, DotDimensionNumbers, LogicalMesh, ParameterProjection,
    ProgramError, Typed, bf16, kernel,
};

/// Each program owns a 128 by 64 output tile and adds `DEPTH` terms to each of its entries per iteration.
#[kernel(requires = left.shape()[1] == right.shape()[0])]
fn product<const DEPTH: usize>(
    #[input(data_type = BF16, rank = 2)] left: &Array,
    #[input(data_type = BF16, rank = 2)] right: &Array,
    #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]], tile = [128, 64], boundary = in_bounds)]
    output: &mut Array,
) {
    let [row, column] = output.tile_index();
    let left_tiles = left.tiles([128, DEPTH]).pad(0.0);
    let right_tiles = right.tiles([DEPTH, 64]).pad(0.0);
    let mut total = zeros::<f32>([128, 64]);
    for index in 0..left.shape()[1].div_ceil(DEPTH) {
        let left_tile = left_tiles.load([row, index]);
        let right_tile = right_tiles.load([index, column]);
        total += left_tile.dot::<f32>(right_tile);
    }
    output.store(total);
}

/// Varies the entries by row and column to distinguish tiles while keeping every partial sum exact in `F32`.
fn matrix(rows: usize, columns: usize) -> Result<Array, ProgramError> {
    Array::from_fn_elements(ArrayType::new_static(DataType::BF16, [rows, columns]), |index| {
        let row = index / columns;
        let column = index % columns;
        Ok(bf16::from_f32(((row + 1) * (column + 2) % 127) as f32 - 63.0))
    })
}

/// Measures the eligible implementations and compares the assembler remarks for two tile sizes.
fn main() -> Result<(), Box<dyn Error>> {
    // Target the same device that will run the search.
    let client = Platform::Cuda.client(None)?;
    let device = client.addressable_devices()?.into_iter().next().ok_or("no addressable CUDA device")?;
    let capability = device.cuda_compute_capability()?;
    let target = Target::new(capability.major(), capability.minor())?;
    let session = Session::builder().client(client).disk_cache_from_env().build()?;
    let mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![Device::from_pjrt(&device)?])?;

    // The depth changes the input tiles and the trip count. All kernels share the same input and output types, so the
    // first specialization supplies the contract for the whole search.
    let left = matrix(1024, 448)?;
    let right = matrix(448, 1024)?;
    let left_type = left.r#type();
    let right_type = right.r#type();
    let (first, binder) = product::specialize::<4>(&left_type, &right_type)?;
    let definitions = [
        ("depth 4", first),
        ("depth 16", product::definition::<16>(&left_type, &right_type)?),
        ("depth 32", product::definition::<32>(&left_type, &right_type)?),
        ("depth 64", product::definition::<64>(&left_type, &right_type)?),
        ("depth 128", product::definition::<128>(&left_type, &right_type)?),
    ];
    let contract = binder.contract("product", 1, session.kernel_environment(&mesh)?, KernelNumerics::Exact)?;

    // Give the reference the same accumulation type as the loop. XLA chooses its own implementation.
    let compilation = CompilationOptions::new(mesh);
    let reference = KernelRegion::new("XLA", compilation.clone(), |inputs| {
        let inputs = inputs.project_parameters::<ArrayType>()?;
        let output = inputs[0].dot_with_accumulation_type(&inputs[1], &DotDimensionNumbers::matmul(), DataType::F32)?;
        Ok(vec![output.into_value()])
    });

    // Hold the target, options and schedule fixed while varying the depth.
    let compiler = Compiler::from_env();
    let options = Options::default();
    let schedule = KernelSchedule::default();
    let binding = KernelCompilerBinding::new(
        compiler.clone(),
        target,
        options.clone(),
        schedule,
        CuTileCustomCallAdapter,
        DEFAULT_KERNEL_VERIFICATION_MAXIMUM_PROGRAMS,
    )?;

    // Require partition views for both loads and the store. Padding makes depth 128 correct, but the last 64 terms
    // cannot fill its input tiles. The tuner keys measurements by the rejection reason, so print the diagnostic with
    // its source location separately.
    let compilation = compilation.with_kernel_compiler_binding(binding.clone());
    let partitions = ["partition[0]", "partition[1]", "partition[2]"];
    let mut alternatives = Vec::with_capacity(definitions.len());
    for (name, definition) in &definitions {
        let report = binding.report(definition)?;
        alternatives.push(match partitions.into_iter().try_for_each(|setting| report.require_applied(setting)) {
            Ok(()) => KernelRegion::kernel(*name, compilation.clone(), definition),
            Err(error) => {
                eprintln!("{name}: {error}");
                KernelRegion::unsupported(*name, "missing a required partition view")
            }
        });
    }

    // Check each alternative against the reference before timing it. The budget includes the reference.
    let budget = KernelTuningBudget::new(1 + alternatives.len(), 10, 101, Duration::from_secs(120))?;
    let report = KernelTuner::for_session(&session).prepare_contract(
        &session,
        &contract,
        reference,
        alternatives,
        &[vec![left, right]],
        &KernelSelectionOptions::new(budget, b"matrix-product-v1"),
        &AtomicBool::new(false),
        &mut KernelCatalog::new(0),
        1,
    )?;

    // The reference comes first and has no assembler remarks. The alternatives follow in declaration order, including
    // skipped kernels.
    let mut measured = Vec::new();
    for (index, candidate) in report.candidates().iter().enumerate() {
        let name = candidate.name();
        if let Some(reason) = candidate.rejection() {
            println!("Skipped {name}: {reason}");
        } else if let (Some(median), Some(p95)) = (candidate.median(), candidate.p95()) {
            println!("{name}: median {median:?}, p95 {p95:?}");
            if index > 0 {
                measured.push(((median, p95), &definitions[index - 1]));
            }
        }
    }
    println!("Selected {} (cache hit: {})", report.winner(), report.cache_hit());

    // Compare the fastest cuTile kernel with the slowest one that passed the checks. As in the tuner, the 95th
    // percentile breaks ties, followed by declaration order.
    measured.sort_by_key(|&(time, _)| time);
    let Some((fastest, rest)) = measured.split_first() else { return Ok(()) };
    let slower = rest.last().filter(|(time, _)| *time > fastest.0);

    // Request remarks only for this comparison, outside the timed search.
    let options = options.with_remarks(true);
    for (_, (name, definition)) in once(fastest).chain(slower) {
        let compiled = definition.verify()?.compile(&compiler, &target, &options, &schedule)?;
        println!("{name}:\n{}", compiled.remarks().unwrap_or("No assembler remarks."));
    }

    Ok(())
}
