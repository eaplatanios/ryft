//! Sums overlapping pairs of tiles in the host interpreter, then compiles the same kernel with a three-stage copy
//! pipeline. Compilation produces Mosaic GPU bytecode and needs no GPU.
//!
//! ```sh
//! cargo run -p ryft --no-default-features --features mosaic --example kernels_mosaic_schedule
//! ```

use std::error::Error;

use ryft::kernels::{KernelCompiler, KernelSchedule, VerifiedKernel};
use ryft::mosaic::kernels::gpu::scheduling::{LoopWork, Schedule, SharedOffset};
use ryft::mosaic::kernels::gpu::{Compiler, Error as GpuError, Options, Target};
use ryft::{Array, Typed, kernel};

/// Assigns the first load to shared bytes 0 to 47. Each stage holds four `F32` values. The second load has its own
/// ring, whose location the compiler chooses after reserving the first one.
fn stage_tiles(kernel: &VerifiedKernel<'_>) -> Result<Schedule, GpuError> {
    let work = LoopWork::new(kernel)?;
    let body = work.entry().only_loop()?.body();
    Schedule::ordinary(&work).with_copies(|copies| {
        copies.stage(&body.load(0)?, 3, Some(SharedOffset::new(0)))?;
        copies.stage(&body.load(1)?, 3, None)
    })
}

/// Adds three adjacent pairs. The middle two tiles each contribute twice.
#[kernel(schedule = stage_tiles -> Result<Schedule, Box<dyn Error>>)]
fn sum(#[input(data_type = F32, rank = 1)] source: &Array, #[output(data_type = F32, shape = [4])] output: &mut Array) {
    let tiles = source.tiles([4]).pad(0.0);
    let mut total = zeros::<f32>([4]);
    for index in 0..3 {
        total += tiles.load([index]) + tiles.load([index + 1]);
    }
    output.store(total);
}

fn main() -> Result<(), Box<dyn Error>> {
    let input = Array::vector((1..=16).map(|value| value as f32).collect::<Vec<_>>())?;
    assert_eq!(sum(&input)?.elements::<f32>()?, [42.0, 48.0, 54.0, 60.0]);

    // `sum::scheduled` builds the definition and runs `stage_tiles` on it once. Direct callers can also pass a verified
    // definition to `stage_tiles`. Neither path changes the portable kernel that computed the sum above.
    let (definition, selection) = sum::scheduled(&input.r#type())?;
    let kernel = definition.verify()?;
    let target = Target::new(9, 0)?;
    let options = Options::default().with_loop_schedule(selection);
    let schedule = KernelSchedule::new();
    let report = Compiler.report(&kernel, &target, &options, &schedule);
    report.require_applied("loop_schedule")?;
    for (name, setting) in report.settings() {
        if name.starts_with("copy_ring[") {
            println!("{name} = {setting:?}");
        }
    }

    let compiled = kernel.compile(&Compiler, &target, &options, &schedule)?;
    assert!(compiled.shared_memory_bytes() >= 2 * 3 * 4 * size_of::<f32>());

    Ok(())
}
