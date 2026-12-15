//! Gather and multiply two BF16 shards inside one cuTile kernel per rank.

use std::time::Instant;

use sha2::{Digest, Sha256};

use ryft_core::{Array, ArrayType, DataType, Typed, bf16};
use ryft_cuda::collectives::CudaPeerKernel;
use ryft_cuda::kernels::cutile::{Compiler, Target};
use ryft_kernels::{KernelPending, KernelSchedule};
use ryft_macros::kernel;

use super::{Inputs, WIDTH};

const ROWS: usize = 128;
const COLUMNS: usize = 128;
const DEPTH: usize = 128;
const ROW_TILES: usize = WIDTH / ROWS;

/// Each program owns the same disjoint rectangle in both results. Adjacent programs use the same right tile and
/// alternate between local and remote reads. The product reads the immutable source directly, so it never waits for
/// another program to populate the gather.
#[kernel(crate = "ryft_kernels", grid(row = ROW_TILES, column = WIDTH / COLUMNS, source = 2))]
fn gather_product(
    #[input(data_type = BF16, rank = 2)] left: &Array,
    #[input(peer = left)] other: &Array,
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
    let matrix = if local { local_rows.load([row, column]) } else { remote_rows.load([row, column]) };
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
            total += remote_tiles.load([row, step]).dot::<f32>(weights.load([step, column]));
        }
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
fn validate(kernel: &mut CudaPeerKernel, inputs: &Inputs, shards: &[[Array; 3]; 2], i: usize) {
    let generation = kernel.upload([&shards[0], &shards[1]]).unwrap();
    kernel.submit(generation).unwrap().r#await().unwrap();
    for rank in 0..2 {
        let outputs = kernel.download(generation, rank).unwrap();
        let [gathered, product] = outputs.as_slice() else { panic!("expected two outputs per rank") };
        assert_eq!(*gathered.r#type(), ArrayType::new_static(DataType::BF16, [2 * WIDTH, WIDTH]));
        assert_eq!(*product.r#type(), ArrayType::new_static(DataType::F32, [2 * WIDTH, WIDTH]));
        inputs.check(i, rank, &gathered.elements::<bf16>().unwrap(), &product.elements::<f32>().unwrap());
    }
}

#[test]
fn test_peer() {
    let inputs = Inputs::read();
    let matrix = ArrayType::new_static(DataType::BF16, [WIDTH, WIDTH]);
    let shards = shards(&inputs, &matrix);
    let start = Instant::now();
    let definition = gather_product::definition(&matrix, &matrix, &ArrayType::scalar(DataType::I32)).unwrap();
    let compiled = Compiler::from_env()
        .compile_peer(&definition, Target::new(10, 0).unwrap(), &KernelSchedule::default())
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
        validate(&mut kernel, &inputs, &shards[i], i);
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
        validate(&mut kernel, &inputs, &shards[i], i);
    }

    let start = Instant::now();
    kernel.shutdown().unwrap();
    let close = start.elapsed();

    println!("peer cubin_sha256 {digest:?}");
    println!("peer compile_ns {}", compilation.as_nanos());
    println!("peer setup_ns {}", setup.as_nanos());
    println!("peer first_call_ns {}", first.as_nanos());
    println!("peer close_ns {}", close.as_nanos());
    println!("peer ryft_peer {samples:?}");
}
