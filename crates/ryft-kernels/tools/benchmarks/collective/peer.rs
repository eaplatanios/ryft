//! Gather and multiply two `BF16` shards using cuTile on each rank.

use std::env;
use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};

use ryft_core::{Array, ArrayType, DataType, Typed, bf16};
use ryft_cuda::collectives::{CudaCollectiveGeneration, CudaCollectiveSchedule, CudaPeerKernel};
use ryft_cuda::kernels::cutile::{CompiledPeerKernel, Compiler, Options, Target};
use ryft_kernels::{KernelPending, KernelSchedule, PeerBinding, PeerKernel};
use ryft_macros::kernel;

use super::matrix::{matrix_pipeline, product};
use super::packing::{pack_matrix_panels, pack_matrix_tiles, panel_dot};
use super::{Inputs, WIDTH, products};

const ROWS: usize = 128;
const COLUMNS: usize = 128;
const DEPTH: usize = 128;
const ROW_TILES: usize = WIDTH / ROWS;
const PERSISTENT_WORKERS: usize = 148;

/// Each program owns the same disjoint rectangle in both results. Adjacent programs use the same right tile and
/// alternate between local and remote reads. The peer window includes all columns of the current row tile. Both
/// outputs can use this window without waiting for another program to populate the gather.
#[kernel(crate = "ryft_kernels", grid(row = ROW_TILES, column = WIDTH / COLUMNS, source = 2))]
fn gather_product(
    #[input(data_type = BF16, rank = 2)] left: &Array,
    #[input(peer = left, chunk_elements = 16384, block = [ROWS, WIDTH], index = [row, 0])] other: &Array,
    #[input(data_type = BF16, rank = 2)] right: &Array,
    #[input(data_type = I32, rank = 0)] rank: &Array,
    #[output(
        data_type = BF16, shape = [2 * WIDTH, WIDTH], block = [ROWS, COLUMNS],
        index = [source * ROW_TILES + row, column],
    )]
    gathered: &mut Array,
    #[output(
        data_type = F32, shape = [2 * WIDTH, WIDTH], block = [ROWS, COLUMNS],
        index = [source * ROW_TILES + row, column],
    )]
    product: &mut Array,
) {
    let local = (source as i32) == rank.load();
    let local_rows = left.tiles([ROWS, COLUMNS]).pad(0.0);
    let remote_rows = other.tiles([ROWS, COLUMNS]).pad(0.0);
    let matrix = if local { local_rows.load([row, column]) } else { remote_rows.load([0, column]) };
    gathered.store(matrix);

    let local_tiles = left.tiles([ROWS, DEPTH]).pad(0.0);
    let remote_tiles = other.tiles([ROWS, DEPTH]).pad(0.0);
    let weights = right.tiles([DEPTH, COLUMNS]).pad(0.0);
    let mut total = zeros::<f32>([ROWS, COLUMNS]);
    if local {
        for step in 0..WIDTH / DEPTH {
            total += local_tiles.load([row, step]).dot::<f32>(weights.load([step, column]));
        }
    } else {
        for step in 0..WIDTH / DEPTH {
            total += remote_tiles.load([0, step]).dot::<f32>(weights.load([step, column]));
        }
    }
    product.store(total);
}

/// The gathered input is also the first result. Both ranks see the same row window.
#[kernel(crate = "ryft_kernels", grid(row = grouped(2 * ROW_TILES, GROUP), column = WIDTH / COLUMNS))]
fn shared_product<const GROUP: usize, const UNROLL: usize>(
    #[input(data_type = BF16, rank = 2)] left: &Array,
    #[input(data_type = BF16, rank = 2)] right: &Array,
    #[input(gather = left, block = [ROWS, WIDTH], index = [row, 0])] gathered: &Array,
    #[output(data_type = F32, shape = [2 * WIDTH, WIDTH], block = [ROWS, COLUMNS], index = [row, column])]
    product: &mut Array,
) {
    let tiles = gathered.tiles([ROWS, DEPTH]).pad(0.0);
    let weights = right.tiles([DEPTH, COLUMNS]).pad(0.0);
    let mut total = zeros::<f32>([ROWS, COLUMNS]);
    #[unroll(UNROLL)]
    for step in 0..WIDTH / DEPTH {
        total += tiles.load([0, step]).dot::<f32>(weights.load([step, column]));
    }
    product.store(total);
}

/// Flatten the output-column and contraction loops so the compiler can prefetch the next product. The dynamic
/// store needs an initialized window. Its initial zero fill counts toward the measured time.
#[kernel(crate = "ryft_kernels", grid(row = grouped(2 * ROW_TILES, 2), column = WIDTH / (COLUMNS * COUNT)))]
fn flat_product<const COUNT: usize>(
    #[input(data_type = BF16, rank = 2)] left: &Array,
    #[input(data_type = BF16, rank = 2, block = [WIDTH, COUNT * COLUMNS], index = [0, column])] right: &Array,
    #[input(gather = left, block = [ROWS, WIDTH], index = [row, 0])] gathered: &Array,
    #[output(data_type = F32, shape = [2 * WIDTH, WIDTH], block = [ROWS, COUNT * COLUMNS], index = [row, column])]
    product: &mut Array,
) {
    let tiles = gathered.tiles([ROWS, DEPTH]).pad(0.0);
    let weights = right.tiles([DEPTH, COLUMNS]).pad(0.0);
    product.store(zeros::<f32>([ROWS, COUNT * COLUMNS]));
    let output = product.tiles([ROWS, COLUMNS]);
    let mut total = zeros::<f32>([ROWS, COLUMNS]);
    for i in 0..COUNT * 32 {
        let step = i % 32;
        let tile = i / 32;
        total += tiles.load([0, step]).dot::<f32>(weights.load([step, tile]));
        if step == 31 {
            output.store([0, tile as u32], total);
            total = zeros::<f32>([ROWS, COLUMNS]);
        }
    }
}

// The scalar operators in the kernel above use the fixed number of contraction steps in this workload.
const _: () = assert!(WIDTH == 32 * DEPTH);

/// Time both ranks through completion with the complete left matrix already resident on each device.
/// The paired launcher requires a peer binding. The body never reads it, so the product has no remote loads.
/// Grouping rows places blocks that read the same weight tile next to each other in the launch grid.
#[kernel(crate = "ryft_kernels", grid(row = grouped(2 * ROW_TILES, GROUP), column = WIDTH / COLUMNS))]
fn local_product<const GROUP: usize, const UNROLL: usize>(
    #[input(data_type = BF16, rank = 2, block = [ROWS, WIDTH], index = [row, 0])] left: &Array,
    #[input(data_type = BF16, rank = 2)] right: &Array,
    #[input(peer = right)] other: &Array,
    #[output(data_type = F32, shape = [2 * WIDTH, WIDTH], block = [ROWS, COLUMNS], index = [row, column])]
    product: &mut Array,
) {
    let tiles = left.tiles([ROWS, DEPTH]).pad(0.0);
    let weights = right.tiles([DEPTH, COLUMNS]).pad(0.0);
    let mut total = zeros::<f32>([ROWS, COLUMNS]);
    #[unroll(UNROLL)]
    for step in 0..WIDTH / DEPTH {
        total += tiles.load([0, step]).dot::<f32>(weights.load([step, column]));
    }
    product.store(total);
}

/// Packing the right operand by whole column panels turns the second tile coordinate into a constant.
/// The gathered input retains its original row order for readback.
#[kernel(crate = "ryft_kernels", grid(row = grouped(2 * ROW_TILES, GROUP), column = WIDTH / COLUMNS))]
fn packed_gather<const GROUP: usize>(
    #[input(data_type = BF16, rank = 2)] left: &Array,
    #[input(data_type = BF16, rank = 2, block = [WIDTH, COLUMNS], index = [column, 0])] right: &Array,
    #[input(gather = left, block = [ROWS, WIDTH], index = [row, 0])] gathered: &Array,
    #[output(data_type = F32, shape = [2 * WIDTH, WIDTH], block = [ROWS, COLUMNS], index = [row, column])]
    product: &mut Array,
) {
    let tiles = gathered.tiles([ROWS, DEPTH]).pad(0.0);
    let weights = right.tiles([DEPTH, COLUMNS]).pad(0.0);
    let mut total = zeros::<f32>([ROWS, COLUMNS]);
    #[unroll(2)]
    for step in 0..WIDTH / DEPTH {
        total += tiles.load([0, step]).dot::<f32>(weights.load([step, 0]));
    }
    product.store(total);
}

/// When neither input is returned, both operands can stay packed between calls. Each row block now occupies
/// a vertical stack of left tiles in contraction order.
#[kernel(crate = "ryft_kernels", grid(row = grouped(2 * ROW_TILES, 2), column = WIDTH / COLUMNS))]
fn packed_local(
    #[input(data_type = BF16, rank = 2, block = [WIDTH / DEPTH * ROWS, DEPTH], index = [row, 0])] left: &Array,
    #[input(data_type = BF16, rank = 2, block = [WIDTH, COLUMNS], index = [column, 0])] right: &Array,
    #[input(peer = right)] other: &Array,
    #[output(data_type = F32, shape = [2 * WIDTH, WIDTH], block = [ROWS, COLUMNS], index = [row, column])]
    product: &mut Array,
) {
    let tiles = left.tiles([ROWS, DEPTH]).pad(0.0);
    let weights = right.tiles([DEPTH, COLUMNS]).pad(0.0);
    let mut total = zeros::<f32>([ROWS, COLUMNS]);
    #[unroll(2)]
    for step in 0..WIDTH / DEPTH {
        total += tiles.load([step, 0]).dot::<f32>(weights.load([step, 0]));
    }
    product.store(total);
}

/// Keep both inputs in panels between calls. Each dot starts from zero and contributes one independently rounded
/// product to the ordered sum. As in the other resident cases, the peer binding is unused.
#[kernel(crate = "ryft_kernels", grid(row = grouped(left.shape()[0], 2), column = right.shape()[0]))]
fn panel_product(
    #[input(data_type = BF16, rank = 3)] left: &Array,
    #[input(data_type = BF16, rank = 3)] right: &Array,
    #[input(peer = right)] other: &Array,
    #[output(
        data_type = F32, shape = [left.shape()[0] * 128, right.shape()[0] * 128],
        block = [128, 128], index = [row, column],
    )]
    product: &mut Array,
) {
    let a = left.tiles([1, 1, 16384]).pad(0.0);
    let b = right.tiles([1, 1, 16384]).pad(0.0);
    let mut total = zeros::<f32>([128, 128]);
    for step in 0..left.shape()[1] {
        total += panel_dot(a.load([row, step, 0]), b.load([column, step, 0]));
    }
    product.store(total);
}

/// Convert both host generations before measuring the cost of a device upload. Both use the same weights, so pack
/// each rank's columns only once and record that cost separately from repeated calls.
fn shards(inputs: &Inputs, matrix: &ArrayType, pack: bool) -> [[[Array; 2]; 2]; 2] {
    let mut right = inputs.right.each_ref().map(|values| Array::from_elements(matrix.clone(), values).unwrap());
    if pack {
        let start = Instant::now();
        let packed = right.each_ref().map(|weights| pack_matrix_tiles(weights, [WIDTH, COLUMNS]).unwrap());
        println!("peer pack_ns {}", start.elapsed().as_nanos());
        right = packed;
    }
    inputs.left.each_ref().map(|left| {
        let (first, second) = left.split_at(WIDTH * WIDTH);
        [0, 1].map(|rank| [Array::from_elements(matrix.clone(), [first, second][rank]).unwrap(), right[rank].clone()])
    })
}

/// Only the resident product omits the gather output.
#[derive(Copy, Clone, PartialEq, Eq)]
enum Case {
    Direct,
    Staged,
    Chunked,
    Gather,
    Local,
    PackedLocal,
    PackedGather,
    PanelLocal,
    PanelGather { schedule: CudaCollectiveSchedule, persistent: bool },
    PipelineGather { schedule: CudaCollectiveSchedule },
    TileGather { schedule: CudaCollectiveSchedule, persistent: bool },
}

impl Case {
    /// Select the schedule before starting the clock. Validation and timing submit the same work.
    fn submit(self, kernel: &mut CudaPeerKernel, generation: CudaCollectiveGeneration) -> Duration {
        if let Self::PanelGather { schedule, .. }
        | Self::PipelineGather { schedule }
        | Self::TileGather { schedule, .. } = self
        {
            let start = Instant::now();
            kernel.submit_with_schedule(generation, schedule).unwrap().r#await().unwrap();
            start.elapsed()
        } else {
            let start = Instant::now();
            kernel.submit(generation).unwrap().r#await().unwrap();
            start.elapsed()
        }
    }
}

/// Compare every gathered row and product element on each rank with the same NumPy references as the library controls.
fn validate<const N: usize>(
    kernel: &mut CudaPeerKernel,
    case: Case,
    inputs: &Inputs,
    shards: &[[Array; N]; 2],
    i: usize,
) {
    let generation = kernel.upload([&shards[0], &shards[1]]).unwrap();
    case.submit(kernel, generation);
    for rank in 0..2 {
        let outputs = kernel.download(generation, rank).unwrap();
        let (product, rest) = outputs.split_last().unwrap();
        assert_eq!(*product.r#type(), ArrayType::new_static(DataType::F32, [2 * WIDTH, WIDTH]));
        let values = product.elements::<f32>().unwrap();
        match (case, rest) {
            (Case::Local | Case::PackedLocal | Case::PanelLocal, []) => inputs.check_product(i, rank, &values),
            (
                Case::Direct
                | Case::Staged
                | Case::Chunked
                | Case::Gather
                | Case::PackedGather
                | Case::PanelGather { .. }
                | Case::PipelineGather { .. }
                | Case::TileGather { .. },
                [gathered],
            ) => {
                assert_eq!(*gathered.r#type(), ArrayType::new_static(DataType::BF16, [2 * WIDTH, WIDTH]));
                inputs.check(i, rank, &gathered.elements::<bf16>().unwrap(), &values);
            }
            _ => panic!("unexpected outputs"),
        }
    }
}

/// Keep the program and reference windows identical in both runs. Only the peer binding changes.
fn measure_gather(case: Case) {
    let inputs = Inputs::read();
    let matrix = ArrayType::new_static(DataType::BF16, [WIDTH, WIDTH]);
    let shards = shards(&inputs, &matrix, false).map(|pair| {
        let [[first, a], [second, b]] = pair;
        [[first, a, Array::scalar(0i32).unwrap()], [second, b, Array::scalar(1i32).unwrap()]]
    });
    measure(case, &inputs, &shards, |_, _| {
        let definition = gather_product::definition(&matrix, &matrix, &ArrayType::scalar(DataType::I32)).unwrap();
        if case == Case::Staged {
            return definition;
        }
        let layout = definition.staging().unwrap();
        let binding = PeerBinding::Input { parameter: layout.parameter(), source: layout.source() };
        PeerKernel::new(definition.definition().clone(), vec![binding]).unwrap()
    });
}

/// Include definition and compilation in the cold cost and validate every output before and after timing.
fn measure<const N: usize>(
    case: Case,
    inputs: &Inputs,
    shards: &[[[Array; N]; 2]; 2],
    define: impl FnOnce(bool, bool) -> PeerKernel,
) {
    let pipeline = matches!(case, Case::PipelineGather { .. });
    let panels = pipeline || matches!(case, Case::PanelLocal | Case::PanelGather { .. });
    let tile = matches!(case, Case::TileGather { .. });
    let variant = if tile { env::var("RYFT_COLLECTIVE_TILE").unwrap() } else { String::new() };
    let grouped = matches!(variant.as_str(), "group8_2" | "packed8_2");
    let tuned = !tile && !panels && env::var("RYFT_COLLECTIVE_TUNED").as_deref() == Ok("1");
    let unroll = variant.ends_with("_2") || (tuned && !matches!(case, Case::Direct | Case::Staged));
    let reuse = tuned && unroll && env::var("RYFT_COLLECTIVE_REUSE").as_deref() == Ok("1");
    let options = if tile {
        let base = Options::new().with_per_shard_launches(true);
        let mode = variant.split_once('_').unwrap().0;
        let size = match mode {
            "cluster2" => Some(2),
            "cluster4" => Some(4),
            _ => None,
        };
        let fixed = !matches!(mode, "ordinary" | "tuned");
        println!("peer cluster_size {}", size.unwrap_or(0));
        println!("peer static_shapes {fixed}");
        let options = base.with_static_shapes(fixed).with_cluster_size(size).unwrap();
        match mode {
            "ordinary" | "static" | "cluster2" | "cluster4" | "flat2" | "flat4" => options,
            "mixed" => options.with_pointer_loads([1]),
            "tuned" => options.with_pointer_loads([1]).with_occupancy(Some(2)).unwrap(),
            // The gathered rows use pointer loads. Keep the weights eligible for TMA across eight row tiles.
            _ if grouped => options.with_pointer_loads([2]).with_occupancy(Some(2)).unwrap(),
            _ => panic!("unknown tile schedule"),
        }
    } else if tuned {
        Options::new()
            .with_occupancy(Some(2))
            .unwrap()
            .with_tma_stores(unroll)
            .with_pointer_loads(reuse.then_some(1))
    } else {
        Options::new()
    };
    let mut schedule = KernelSchedule::default();
    if pipeline
        || matches!(case, Case::PanelGather { persistent: true, .. } | Case::TileGather { persistent: true, .. })
    {
        schedule = schedule.with_persistent_workers(NonZeroUsize::new(PERSISTENT_WORKERS).unwrap());
        println!("peer persistent_workers {PERSISTENT_WORKERS}");
    }

    let start = Instant::now();
    let definition = define(unroll, reuse);
    let native = if pipeline {
        Some(matrix_pipeline::<bf16, 2, 2, 3, 3>(&definition, &schedule).unwrap())
    } else {
        panels.then(|| products::bind(&definition, &schedule))
    };
    let options = if let Some(binding) = &native { options.with_ptx(binding.clone()) } else { options };
    let compiled = Compiler::from_env()
        .compile_peer_with_options(&definition, Target::new(10, 0).unwrap(), &options, &schedule)
        .unwrap();
    let compilation = start.elapsed();
    let digest = hex::encode(Sha256::digest(compiled.artifact().bytes()));

    // Exercise the restored artifact and reject a fallback to the ordinary Tile IR launch.
    let compiled = if let Some(binding) = &native {
        let start = Instant::now();
        let restored = CompiledPeerKernel::from_manifest_with_ptx(
            &definition,
            compiled.manifest(),
            compiled.artifact().bytes().to_vec(),
            binding,
        )
        .unwrap();
        println!("peer restore_ns {}", start.elapsed().as_nanos());
        let launch = restored.artifact().launch_dimensions();
        assert_eq!(restored.uses_per_shard_launches(), !matches!(case, Case::PanelLocal));
        assert_eq!(launch.block(), [192, 1, 1]);
        if restored.uses_per_shard_launches() {
            let blocks = if pipeline || matches!(case, Case::PanelGather { persistent: true, .. }) {
                PERSISTENT_WORKERS
            } else {
                ROW_TILES * (WIDTH / COLUMNS)
            };
            assert_eq!(launch.grid(), [blocks as u32, 1, 1]);
            println!("peer blocks_per_shard {}", launch.grid()[0]);
        }
        println!("peer block_threads {}", launch.block()[0]);
        println!("peer pipeline_stages 3");
        restored
    } else if tile {
        let restored =
            CompiledPeerKernel::from_manifest(&definition, compiled.manifest(), compiled.artifact().bytes().to_vec())
                .unwrap();
        assert!(restored.uses_per_shard_launches());
        let launch = restored.artifact().launch_dimensions();
        assert_eq!(launch.block(), [1, 1, 1]);
        println!("peer blocks_per_shard {}", launch.grid()[0]);
        println!("peer block_threads {}", launch.block()[0]);
        restored
    } else {
        compiled
    };

    let start = Instant::now();
    // SAFETY: The runner selects an NVLink pair for the freshly compiled kernel and owns both contexts until shutdown.
    let mut kernel = unsafe { CudaPeerKernel::new([0, 1], compiled) }.unwrap();
    let generation = kernel.upload([&shards[0][0], &shards[0][1]]).unwrap();
    let setup = start.elapsed();
    let first = case.submit(&mut kernel, generation);

    for i in [0, 1] {
        validate(&mut kernel, case, inputs, &shards[i], i);
    }

    let generation = kernel.upload([&shards[0][0], &shards[0][1]]).unwrap();
    let mut samples = Vec::with_capacity(36);
    for trial in 0..42 {
        let elapsed = case.submit(&mut kernel, generation);
        if trial >= 6 {
            samples.push(elapsed.as_nanos());
        }
    }

    for i in [1, 0] {
        validate(&mut kernel, case, inputs, &shards[i], i);
    }

    let start = Instant::now();
    kernel.shutdown().unwrap();
    let close = start.elapsed();

    if let Some(layout) = definition.staging() {
        println!("peer chunk_elements {}", layout.chunk_elements());
        println!("peer staging_bytes {}", layout.shards() * (layout.data_bytes() + layout.flag_bytes()));
    }
    let name = match case {
        Case::Direct => "ryft_peer",
        Case::Staged => "ryft_staged",
        Case::Local => "ryft_local",
        Case::Chunked => "ryft_chunked",
        Case::Gather => "ryft_gather",
        Case::PackedGather => "ryft_packed_gather",
        Case::PackedLocal => "ryft_packed_local",
        Case::PanelLocal => "ryft_panel_local",
        Case::TileGather { schedule, .. } => {
            println!("peer gather_overlap {}", schedule == CudaCollectiveSchedule::Overlapped);
            "ryft_tile"
        }
        Case::PipelineGather { schedule } => {
            let overlap = schedule == CudaCollectiveSchedule::Overlapped;
            println!("peer gather_overlap {overlap}");
            if overlap { "ryft_pipeline_gather" } else { "ryft_pipeline_serial" }
        }
        Case::PanelGather { schedule, persistent } => {
            let overlap = schedule == CudaCollectiveSchedule::Overlapped;
            println!("peer gather_overlap {overlap}");
            match (persistent, overlap) {
                (false, false) => "ryft_panel_serial",
                (false, true) => "ryft_panel_gather",
                (true, false) => "ryft_persistent_serial",
                (true, true) => "ryft_persistent_gather",
            }
        }
    };
    println!("peer unroll {}", if unroll { 2 } else { 1 });
    let row_group = if grouped {
        8
    } else if reuse || panels || tile {
        2
    } else {
        1
    };
    println!("peer row_group {row_group}");
    println!("peer pointer_loads {:?}", options.pointer_loads());
    println!("peer occupancy {}", options.occupancy().unwrap_or(0));
    println!("peer tma_stores {}", options.tma_stores());
    println!("peer cubin_sha256 {digest:?}");
    println!("peer compile_ns {}", compilation.as_nanos());
    println!("peer setup_ns {}", setup.as_nanos());
    println!("peer first_call_ns {}", first.as_nanos());
    println!("peer close_ns {}", close.as_nanos());
    println!("peer {name} {samples:?}");
}

#[test]
fn test_peer() {
    measure_gather(Case::Direct);
}

#[test]
fn test_staged() {
    measure_gather(Case::Staged);
}

/// Compare a Tile IR variant against both native launch schedules with the same inputs and reference.
#[test]
fn test_tile() {
    let variant = env::var("RYFT_COLLECTIVE_TILE").unwrap();
    let schedule = match env::var("RYFT_COLLECTIVE_COPY").unwrap().as_str() {
        "serial" => CudaCollectiveSchedule::Serial,
        "overlap" => CudaCollectiveSchedule::Overlapped,
        _ => panic!("unknown copy schedule"),
    };
    let persistent = env::var("RYFT_COLLECTIVE_WORKERS").unwrap() == "148";
    let inputs = Inputs::read();
    let matrix = ArrayType::new_static(DataType::BF16, [WIDTH, WIDTH]);
    let shards = shards(&inputs, &matrix, variant == "packed8_2");
    measure(Case::TileGather { schedule, persistent }, &inputs, &shards, |unroll, _| {
        let define = match variant.as_str() {
            "flat2_1" => flat_product::definition::<2>,
            "flat4_1" => flat_product::definition::<4>,
            "group8_2" => shared_product::definition::<8, 2>,
            "packed8_2" => packed_gather::definition::<8>,
            _ if unroll => shared_product::definition::<2, 2>,
            _ => shared_product::definition::<2, 1>,
        };
        define(&matrix, &shards[0][0][1].r#type()).unwrap()
    });
}

/// The three-stage schedules use the ordinary dense product with paired rows and no loop unrolling.
fn measure_shared(case: Case) {
    let inputs = Inputs::read();
    let matrix = ArrayType::new_static(DataType::BF16, [WIDTH, WIDTH]);
    let shards = shards(&inputs, &matrix, case == Case::PackedGather);
    measure(case, &inputs, &shards, |unroll, reuse| {
        if case == Case::PackedGather {
            return packed_gather::definition::<2>(&matrix, &shards[0][0][1].r#type()).unwrap();
        }
        if matches!(case, Case::PipelineGather { .. }) {
            return product::definition::<bf16, 2, 2, 3, 3>(&matrix, &matrix).unwrap();
        }
        if matches!(case, Case::PanelGather { .. }) {
            return shared_product::definition::<2, 1>(&matrix, &matrix).unwrap();
        }
        let define = if reuse {
            shared_product::definition::<2, 2>
        } else if unroll {
            shared_product::definition::<1, 2>
        } else {
            shared_product::definition::<1, 1>
        };
        let definition = define(&matrix, &matrix).unwrap();
        if case == Case::Gather {
            return definition;
        }
        let (parameter, source) = definition.gathered_input().unwrap();
        let binding = PeerBinding::GatheredInput { parameter, source, chunk_elements: Some(16384) };
        PeerKernel::new(definition.definition().clone(), vec![binding]).unwrap()
    });
}

#[test]
fn test_gather() {
    measure_shared(Case::Gather);
}

#[test]
fn test_chunked() {
    measure_shared(Case::Chunked);
}

#[test]
fn test_packed_gather() {
    measure_shared(Case::PackedGather);
}

#[test]
fn test_panel_serial() {
    measure_shared(Case::PanelGather { schedule: CudaCollectiveSchedule::Serial, persistent: false });
}

#[test]
fn test_panel_gather() {
    measure_shared(Case::PanelGather { schedule: CudaCollectiveSchedule::Overlapped, persistent: false });
}

#[test]
fn test_pipeline_serial() {
    measure_shared(Case::PipelineGather { schedule: CudaCollectiveSchedule::Serial });
}

#[test]
fn test_pipeline_gather() {
    measure_shared(Case::PipelineGather { schedule: CudaCollectiveSchedule::Overlapped });
}

#[test]
fn test_persistent_serial() {
    measure_shared(Case::PanelGather { schedule: CudaCollectiveSchedule::Serial, persistent: true });
}

#[test]
fn test_persistent_gather() {
    measure_shared(Case::PanelGather { schedule: CudaCollectiveSchedule::Overlapped, persistent: true });
}

/// Prepare both generations outside the resident loop. Charge preparation of both weights and the first full
/// left input once. The second generation is for validation only.
fn measure_local(case: Case) {
    let inputs = Inputs::read();
    let full = ArrayType::new_static(DataType::BF16, [2 * WIDTH, WIDTH]);
    let matrix = ArrayType::new_static(DataType::BF16, [WIDTH, WIDTH]);
    let right = inputs.right.each_ref().map(|values| Array::from_elements(matrix.clone(), values).unwrap());
    let left = inputs.left.each_ref().map(|values| Array::from_elements(full.clone(), values).unwrap());
    let (left, right) = if matches!(case, Case::PackedLocal | Case::PanelLocal) {
        let pack = |matrix: &Array, weights: bool| {
            if case == Case::PanelLocal {
                pack_matrix_panels(matrix, weights).unwrap()
            } else {
                pack_matrix_tiles(matrix, if weights { [WIDTH, COLUMNS] } else { [ROWS, DEPTH] }).unwrap()
            }
        };
        let start = Instant::now();
        let right = right.each_ref().map(|matrix| pack(matrix, true));
        let initial = pack(&left[0], false);
        println!("peer pack_ns {}", start.elapsed().as_nanos());
        ([initial, pack(&left[1], false)], right)
    } else {
        (left, right)
    };
    let shards = left.map(|left| right.each_ref().map(|weights| [left.clone(), weights.clone()]));
    measure(case, &inputs, &shards, |unroll, reuse| {
        let define = if case == Case::PanelLocal {
            panel_product::definition
        } else if case == Case::PackedLocal {
            packed_local::definition
        } else if reuse {
            local_product::definition::<2, 2>
        } else if unroll {
            local_product::definition::<1, 2>
        } else {
            local_product::definition::<1, 1>
        };
        let [left, right] = &shards[0][0];
        define(&left.r#type(), &right.r#type()).unwrap()
    });
}

#[test]
fn test_local() {
    measure_local(Case::Local);
}

#[test]
fn test_packed_local() {
    measure_local(Case::PackedLocal);
}

#[test]
fn test_panel_local() {
    measure_local(Case::PanelLocal);
}
