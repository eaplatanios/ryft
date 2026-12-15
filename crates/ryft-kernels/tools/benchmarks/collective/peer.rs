//! Gather and multiply two BF16 shards inside one cuTile kernel per rank.

use std::env;
use std::time::Instant;

use sha2::{Digest, Sha256};

use ryft_core::{Array, ArrayType, DataType, Typed, bf16};
use ryft_cuda::collectives::CudaPeerKernel;
use ryft_cuda::kernels::cutile::{Compiler, Options, Target};
use ryft_kernels::{KernelPending, KernelSchedule, PeerBinding, PeerKernel};
use ryft_macros::kernel;

use super::{Inputs, WIDTH};

const ROWS: usize = 128;
const COLUMNS: usize = 128;
const DEPTH: usize = 128;
const ROW_TILES: usize = WIDTH / ROWS;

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

/// Time both ranks through completion with the complete left matrix already resident on each device.
/// The paired launcher requires a peer binding. The body never reads it, so the product has no remote loads.
#[kernel(crate = "ryft_kernels", grid(row = 2 * ROW_TILES, column = WIDTH / COLUMNS))]
fn local_product<const UNROLL: usize>(
    #[input(data_type = BF16, rank = 2)] left: &Array,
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
        total += tiles.load([row, step]).dot::<f32>(weights.load([step, column]));
    }
    product.store(total);
}

/// Convert both host generations before measuring the cost of a device upload.
fn shards(inputs: &Inputs, matrix: &ArrayType) -> [[[Array; 3]; 2]; 2] {
    let right = inputs.right.each_ref().map(|values| Array::from_elements(matrix.clone(), values).unwrap());
    inputs.left.each_ref().map(|left| {
        let (first, second) = left.split_at(WIDTH * WIDTH);
        [0, 1].map(|rank| {
            [
                Array::from_elements(matrix.clone(), [first, second][rank]).unwrap(),
                right[rank].clone(),
                Array::scalar(rank as i32).unwrap(),
            ]
        })
    })
}

/// Only the resident product omits the gather output.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Case {
    Direct,
    Staged,
    Local,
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
    kernel.submit(generation).unwrap().r#await().unwrap();
    for rank in 0..2 {
        let outputs = kernel.download(generation, rank).unwrap();
        let (product, rest) = outputs.split_last().unwrap();
        assert_eq!(*product.r#type(), ArrayType::new_static(DataType::F32, [2 * WIDTH, WIDTH]));
        let values = product.elements::<f32>().unwrap();
        match (case, rest) {
            (Case::Local, []) => inputs.check_product(i, rank, &values),
            (Case::Direct | Case::Staged, [gathered]) => {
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
    let shards = shards(&inputs, &matrix);
    measure(case, &inputs, &shards, |_| {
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
    define: impl FnOnce(bool) -> PeerKernel,
) {
    // Grouping two products helped only the local case. The gather benefited from reserving shared memory for loads.
    let tuned = env::var("RYFT_COLLECTIVE_TUNED").as_deref() == Ok("1");
    let unroll = tuned && case == Case::Local;
    let options = if tuned {
        Options::new().with_occupancy(Some(2)).unwrap().with_tma_stores(case == Case::Local)
    } else {
        Options::new()
    };
    let start = Instant::now();
    let definition = define(unroll);
    let compiled = Compiler::from_env()
        .compile_peer_with_options(&definition, Target::new(10, 0).unwrap(), &options, &KernelSchedule::default())
        .unwrap();
    let compilation = start.elapsed();
    let digest = hex::encode(Sha256::digest(compiled.artifact().bytes()));

    let start = Instant::now();
    // SAFETY: The runner selects an NVLink pair for the freshly compiled kernel and owns both contexts until shutdown.
    let mut kernel = unsafe { CudaPeerKernel::new([0, 1], compiled) }.unwrap();
    let generation = kernel.upload([&shards[0][0], &shards[0][1]]).unwrap();
    let setup = start.elapsed();
    let start = Instant::now();
    kernel.submit(generation).unwrap().r#await().unwrap();
    let first = start.elapsed();

    for i in [0, 1] {
        validate(&mut kernel, case, inputs, &shards[i], i);
    }

    let generation = kernel.upload([&shards[0][0], &shards[0][1]]).unwrap();
    let mut samples = Vec::with_capacity(36);
    for trial in 0..42 {
        let start = Instant::now();
        kernel.submit(generation).unwrap().r#await().unwrap();
        let elapsed = start.elapsed();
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
        println!("peer staging_bytes {}", layout.data_bytes() + layout.flag_bytes());
    }
    let name = match case {
        Case::Direct => "ryft_peer",
        Case::Staged => "ryft_staged",
        Case::Local => "ryft_local",
    };
    println!("peer unroll {}", if unroll { 2 } else { 1 });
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

#[test]
fn test_local() {
    let inputs = Inputs::read();
    let full = ArrayType::new_static(DataType::BF16, [2 * WIDTH, WIDTH]);
    let matrix = ArrayType::new_static(DataType::BF16, [WIDTH, WIDTH]);
    let right = inputs.right.each_ref().map(|values| Array::from_elements(matrix.clone(), values).unwrap());
    let shards = inputs.left.each_ref().map(|values| {
        let left = Array::from_elements(full.clone(), values).unwrap();
        [0, 1].map(|rank| [left.clone(), right[rank].clone()])
    });

    measure(Case::Local, &inputs, &shards, |unroll| {
        let define = if unroll { local_product::definition::<2> } else { local_product::definition::<1> };
        define(&full, &matrix).unwrap()
    });
}
