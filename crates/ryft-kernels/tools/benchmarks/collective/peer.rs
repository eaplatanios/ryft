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
fn gather_product<const UNROLL: usize>(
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
        #[unroll(UNROLL)]
        for step in 0..WIDTH / DEPTH {
            total += local_tiles.load([row, step]).dot::<f32>(weights.load([step, column]));
        }
    } else {
        #[unroll(UNROLL)]
        for step in 0..WIDTH / DEPTH {
            total += remote_tiles.load([0, step]).dot::<f32>(weights.load([step, column]));
        }
    }
    product.store(total);
}

/// Keep both ranks and the same submission cost. The complete left matrix is already resident on each device.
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

/// Compare every gathered row and product element on each rank with the same NumPy references as the library controls.
fn validate<const N: usize>(kernel: &mut CudaPeerKernel, inputs: &Inputs, shards: &[[Array; N]; 2], i: usize) {
    let generation = kernel.upload([&shards[0], &shards[1]]).unwrap();
    kernel.submit(generation).unwrap().r#await().unwrap();
    for rank in 0..2 {
        let outputs = kernel.download(generation, rank).unwrap();
        let product = match outputs.as_slice() {
            [product] if N == 2 => product,
            [gathered, product] if N == 3 => {
                assert_eq!(*gathered.r#type(), ArrayType::new_static(DataType::BF16, [2 * WIDTH, WIDTH]));
                assert!(gathered.elements::<bf16>().unwrap() == inputs.left[i], "invalid gather on rank {rank}");
                product
            }
            _ => panic!("unexpected outputs"),
        };
        assert_eq!(*product.r#type(), ArrayType::new_static(DataType::F32, [2 * WIDTH, WIDTH]));
        inputs.check_product(i, rank, &product.elements::<f32>().unwrap());
    }
}

/// Both configurations keep the matrix shapes, precision, order of addition and reference checks identical.
fn tuned() -> bool {
    env::var("RYFT_COLLECTIVE_TUNED").as_deref() == Ok("1")
}

/// Keep the program and reference windows identical in both runs. Only the peer binding changes.
fn measure_gather(staged: bool) {
    let inputs = Inputs::read();
    let matrix = ArrayType::new_static(DataType::BF16, [WIDTH, WIDTH]);
    let shards = shards(&inputs, &matrix);
    let start = Instant::now();
    let define = if tuned() { gather_product::definition::<2> } else { gather_product::definition::<1> };
    let mut definition = define(&matrix, &matrix, &ArrayType::scalar(DataType::I32)).unwrap();
    if !staged {
        let layout = definition.staging().unwrap();
        let binding = PeerBinding::Input { parameter: layout.parameter(), source: layout.source() };
        definition = PeerKernel::new(definition.definition().clone(), vec![binding]).unwrap();
    }
    let case = if staged { "ryft_staged" } else { "ryft_peer" };
    measure(case, &inputs, &shards, definition, start);
}

/// Include definition and compilation in the cold cost and validate every output before and after timing.
fn measure<const N: usize>(
    case: &str,
    inputs: &Inputs,
    shards: &[[[Array; N]; 2]; 2],
    definition: PeerKernel,
    start: Instant,
) {
    // The gather also stores a BF16 tile. Reserve shared memory for loads in that case.
    let options =
        if tuned() { Options::new().with_occupancy(Some(2)).unwrap().with_tma_stores(N == 2) } else { Options::new() };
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
        validate(&mut kernel, inputs, &shards[i], i);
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
        validate(&mut kernel, inputs, &shards[i], i);
    }

    let start = Instant::now();
    kernel.shutdown().unwrap();
    let close = start.elapsed();

    if let Some(layout) = definition.staging() {
        println!("peer chunk_elements {}", layout.chunk_elements());
        println!("peer staging_bytes {}", layout.data_bytes() + layout.flag_bytes());
    }
    println!("peer unroll {}", if tuned() { 2 } else { 1 });
    println!("peer occupancy {}", options.occupancy().unwrap_or(0));
    println!("peer tma_stores {}", options.tma_stores());
    println!("peer cubin_sha256 {digest:?}");
    println!("peer compile_ns {}", compilation.as_nanos());
    println!("peer setup_ns {}", setup.as_nanos());
    println!("peer first_call_ns {}", first.as_nanos());
    println!("peer close_ns {}", close.as_nanos());
    println!("peer {case} {samples:?}");
}

#[test]
fn test_peer() {
    measure_gather(false);
}

#[test]
fn test_staged() {
    measure_gather(true);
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

    let start = Instant::now();
    let define = if tuned() { local_product::definition::<2> } else { local_product::definition::<1> };
    let definition = define(&full, &matrix).unwrap();
    measure("ryft_local", &inputs, &shards, definition, start);
}
