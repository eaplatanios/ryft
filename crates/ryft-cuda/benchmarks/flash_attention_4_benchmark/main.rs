// Benchmark grouped-query attention and its pullback on B200 and DGX Spark.
// Run `cargo bench -p ryft-cuda --features ptx,kernels --bench flash_attention_4_benchmark`.
// See `docs/src/kernels/flash-attention-4.md` for the file protocol, GPU schedules and profiling commands.

// The standalone tour uses the facade's paths, including `::ryft::kernels` in generated code.
// Provide those paths from this target's dependencies without a dependency back on the facade.
extern crate self as ryft;

// Cargo sets `cfg(test)` for both targets. The benchmark omits `#[test]` functions, leaving their
// helpers and imports unused. Restrict the lint exceptions to the test modules and the imported tour.
mod benchmark;
mod compiler;
mod definitions;
// Keep the benchmark and the standalone tour on the same causal kernels.
#[path = "../../../ryft/examples/kernels/flash_attention_4.rs"]
#[allow(dead_code, unused_imports)]
mod flash_attention_4;
#[cfg(test)]
#[allow(dead_code, unused_imports)]
mod graph;

use std::error::Error;
use std::path::PathBuf;
use std::process::ExitCode;
use std::{env, fs};

use ryft_core::{
    Array, ArrayIrType, ArrayIrValue, ArrayType, CapturePlacementContext, ConvertElementType, DataType, NamedAxes,
    ProgramError, ProjectedValue, StagingContext, Tracer,
};
use ryft_cuda as cuda;
use ryft_cuda::kernels::ptx::attention::{Kernel, Workload};
use ryft_cuda::kernels::ptx::{Assembler, Device, Target, VerifiedProgram};
use ryft_kernels as kernels;
use ryft_macros::kernel;

use benchmark::Protocol;
use flash_attention_4::{parse_target, write_ptx};

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

/// Runs the case that the environment selects, or prints the resources of all kernels and replays synthetic inputs.
fn run() -> Result<(), Box<dyn Error>> {
    let protocol = Protocol::from_env()?;
    if let Some(case) = env::var_os("CASE").map(PathBuf::from) {
        return benchmark::run_case(&Device::new()?, &case, &Assembler::from_env(), protocol);
    }

    let device = match Device::new() {
        Ok(device) => Ok(device),
        Err(error) if error.is_unavailable() => Err(error),
        Err(error) => return Err(error.into()),
    };

    let target = match (env::var_os("TARGET"), &device) {
        (Some(name), _) => parse_target(&name.to_string_lossy())?,
        (None, Ok(device)) => device.target()?,
        (None, Err(_)) => Target::Sm100a,
    };

    let folder = env::var_os("PTX").map(PathBuf::from);
    let inspect = |tokens| -> Result<_, Box<dyn Error>> {
        let workload = Workload::for_target(target, tokens, 32, 8, 128)?;
        let pack_factor = workload.pack_factor();
        println!("{tokens} tokens for {target}, query heads for each row head: {pack_factor}");
        let (pass, duration) = protocol.trace(workload)?;
        for (kernel, program) in pass.programs() {
            print_resources(kernel, &workload, program);
            if let Some(folder) = &folder {
                fs::create_dir_all(folder)?;
                write_ptx(folder, program.signature().name(), tokens, &program.emit(None)?)?;
            }
        }
        Ok((pass, duration))
    };

    let shortest = inspect(2048)?;
    inspect(8192)?;
    inspect(32768)?;

    match device {
        Ok(device) if device.target()? == target => {
            benchmark::run_synthetic(&device, shortest, &Assembler::from_env(), protocol)
        }
        Ok(_) => {
            println!("The graph did not run because the kernels are for another GPU");
            Ok(())
        }
        Err(error) => {
            println!("The graph did not run because {error}");
            Ok(())
        }
    }
}

/// Prints what the launch of a checked kernel provides.
fn print_resources(kernel: Kernel, workload: &Workload, program: &VerifiedProgram) {
    let (resources, [columns, rows, _]) = (program.resources(), kernel.grid(workload));
    println!(
        "  {:<32} {:>3} x {:<2} blocks, {} per cluster, {} threads, {:>6} bytes of shared memory, PTX {}",
        program.signature().name(),
        columns,
        rows,
        resources.blocks_per_cluster(),
        resources.threads(),
        resources.shared_bytes(),
        program.ptx_version(),
    );
}

#[cfg(test)]
#[allow(dead_code, unused_imports)]
mod tests {
    use super::*;

    /// Returns the exact values of a `BF16` array.
    pub(super) fn widen(bytes: &[u8]) -> Vec<f64> {
        let values = bytes.as_chunks::<2>().0.iter();
        values.map(|[low, high]| f64::from(f32::from_le_bytes([0, 0, *low, *high]))).collect()
    }

    #[test]
    fn test_parse_target() {
        assert_eq!(parse_target("sm_100a"), Ok(Target::Sm100a));
        assert_eq!(parse_target("sm_121"), Ok(Target::Sm121));
        assert_eq!(parse_target("sm_90a").unwrap_err(), "`TARGET` must be `sm_100a` or `sm_121`, got `sm_90a`");
    }
}
