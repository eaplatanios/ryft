//! Runs the loop forms of the `ryft-kernels` README in the host interpreter: a staged range loop that accumulates
//! matrix products, serial and pipelined loads of a few rows, a pipeline over pairs of matrix chunks, an explicitly
//! traced pipeline over selected blocks, a blocked matrix product that traces two contraction steps together and a
//! windowed pipeline over a long weighted reduction.
//!
//! ```sh
//! cargo run -p ryft --no-default-features --example kernels_loops
//! ```

use std::error::Error;

use ryft::kernels::{
    Grid, KernelCallOperation, KernelContextExtension, KernelDefinition, KernelError, KernelParameter,
    KernelParameterAccess, TileStream,
};
use ryft::{Add, Array, ArrayType, DataType, Dot, DotDimensionNumbers, ReferenceWrite, bf16, kernel};

/// Adds one `[8, 16]` product per leading tile. The staged range loop traces its body once.
#[kernel]
fn accumulate_products(
    #[input(data_type = BF16, rank = 3)] left: &Array,
    #[input(data_type = BF16, rank = 3)] right: &Array,
    #[output(data_type = F32, shape = [8, 16])] output: &mut Array,
) {
    let mut total = zeros::<f32>([8, 16]);
    for i in 0..left.shape()[0] {
        let a = left.dynamic_index(0, i).load();
        let b = right.dynamic_index(0, i).load();
        total += a.dot::<f32>(b);
    }
    output.store(total);
}

/// Sums each column of a matrix with at most eight rows, copying the next row while adding the current one.
#[kernel]
fn column_sums(
    #[input(data_type = F32, rank = 2)] matrix: &Array,
    #[output(data_type = F32, shape = [matrix.shape()[1]])] output: &mut Array,
) {
    let mut sums = zeros::<f32>([matrix.shape()[1]]);

    #[pipeline(8)]
    for (_, row) in matrix {
        sums += row;
    }

    output.store(sums);
}

/// Computes the same sums as [`column_sums`] with one ordinary load per row.
#[kernel]
fn serial_column_sums(
    #[input(data_type = F32, rank = 2)] matrix: &Array,
    #[output(data_type = F32, shape = [matrix.shape()[1]])] output: &mut Array,
) {
    let mut sums = zeros::<f32>([matrix.shape()[1]]);

    #[unroll]
    for i in 0..matrix.shape()[0] {
        sums += matrix.index(0, i).load();
    }

    output.store(sums);
}

/// Multiplies a `[128, K]` matrix by a `[K, 128]` matrix, advancing both inputs by 128 along the contraction axis.
#[kernel(requires = left.shape()[1] == right.shape()[0])]
fn pipelined_product(
    #[input(data_type = F32, rank = 2)] left: &Array,
    #[input(data_type = F32, rank = 2)] right: &Array,
    #[output(data_type = F32, shape = [128, 128])] output: &mut Array,
) {
    let mut total = zeros::<f32>([128, 128]);

    #[pipeline(32, stages = 3, results = 2)]
    for (_, (a, b)) in (left.chunks(1, 128), right.chunks(0, 128)) {
        let product = a.dot::<f32>(b);
        total += product;
    }

    output.store(total);
}

/// Traces the product of the second row of blocks of a `[128, 96]` matrix and the third column of blocks of a
/// `[96, 192]` matrix. Each of the three steps contracts 32 elements.
fn selected_blocks_product() -> Result<KernelDefinition, KernelError> {
    let input = KernelParameterAccess::ReadOnly;
    let parameters = vec![
        KernelParameter::whole_array(ArrayType::new_static(DataType::F32, [128, 96]), input)?,
        KernelParameter::whole_array(ArrayType::new_static(DataType::F32, [96, 192]), input)?,
        KernelParameter::whole_array(ArrayType::new_static(DataType::F32, [64, 64]), KernelParameterAccess::WriteOnly)?,
    ];
    KernelDefinition::trace(KernelCallOperation::new(Grid::empty(), parameters)?, |(references, _)| {
        let [a, b, output] = references.try_into().unwrap_or_else(|_| unreachable!());
        let context = a.context();
        let mut total = context.zeros::<f32>([64, 64])?;
        let left = TileStream::blocks(&a, &[64, 32], &[[1, 0], [1, 1], [1, 2]]);
        let right = TileStream::blocks(&b, &[32, 64], &[[0, 2], [1, 2], [2, 2]]);
        context.tile_pipeline_group([left, right], 3, 2, |_, [left, right]| {
            total = total.add(&left.dot(&right, &DotDimensionNumbers::matmul())?)?;
            Ok(())
        })?;
        output.write(&total)
    })
}

/// Multiplies `[16, 32]` by `[32, 16]` in `[8, 8]` tiles. Grouping the rows in pairs places the two programs that read
/// the same right tile next to each other in grid order.
#[kernel(grid(row = grouped(2, 2), column = 2))]
fn blocked_product<const DEPTH_TILES: usize>(
    #[input(data_type = F32, rank = 2)] left: &Array,
    #[input(data_type = F32, rank = 2)] right: &Array,
    #[output(data_type = F32, shape = [16, 16], block = [8, 8], index = [row, column])] output: &mut Array,
) {
    let left_tiles = left.tiles([8, 8]).pad(0.0);
    let right_tiles = right.tiles([8, 8]).pad(0.0);
    let mut total = zeros::<f32>([8, 8]);

    #[unroll(2)]
    for k in 0..DEPTH_TILES {
        total += left_tiles.load([row, k]).dot::<f32>(right_tiles.load([k, column]));
    }

    output.store(total);
}

/// Accumulates a weighted sum of the rows of a long matrix, copying four rows per window.
#[kernel]
fn weighted_column_sums(
    #[input(data_type = F32, rank = 2)] matrix: &Array,
    #[input(data_type = F32, rank = 1)] weights: &Array,
    #[output(data_type = F32, shape = [matrix.shape()[1]])] output: &mut Array,
) {
    let mut sums = zeros::<f32>([matrix.shape()[1]]);

    #[pipeline(4096, window = 4, stages = 2)]
    for (i, row) in matrix {
        sums += row * weights.dynamic_index(0, i).load();
    }

    output.store(sums);
}

fn main() -> Result<(), Box<dyn Error>> {
    // Tile `t` of the right input holds `t + 1` everywhere, so each of its 16 products adds `16 * (t + 1)`. Two tiles
    // give 16 + 32 = 48 in every output element.
    let left = Array::from_elements(ArrayType::new_static(DataType::BF16, [2, 8, 16]), &[bf16::ONE; 2 * 8 * 16])?;
    let right = (0..2 * 16 * 16).map(|index| bf16::from_f32((index / (16 * 16) + 1) as f32)).collect::<Vec<_>>();
    let right = Array::from_elements(ArrayType::new_static(DataType::BF16, [2, 16, 16]), &right)?;
    let products = accumulate_products(&left, &right)?;
    assert_eq!(products.elements::<f32>()?, vec![48.0; 8 * 16]);

    // Both loops see the rows `[1, 2]`, `[3, 4]` and `[5, 6]`.
    let matrix = Array::matrix(3, 2, vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    let sums = Array::vector(vec![9.0f32, 12.0])?;
    assert_eq!(column_sums(&matrix)?, sums);
    assert_eq!(serial_column_sums(&matrix)?, sums);

    // With K = 256, the pipeline takes two steps. The right rows of the second chunk hold 2 instead of 1, so every
    // output element is 128 * 1 + 128 * 2 = 384.
    let left = Array::matrix(128, 256, vec![1.0f32; 128 * 256])?;
    let right = (0..256 * 128).map(|index| (index / (128 * 128) + 1) as f32).collect::<Vec<_>>();
    let right = Array::matrix(256, 128, right)?;
    assert_eq!(pipelined_product(&left, &right)?.elements::<f32>()?, vec![384.0; 128 * 128]);

    // Every element of a block holds its number in row-major block order, starting at 1. The left row holds blocks 4, 5
    // and 6, and the right column holds blocks 3, 6 and 9. Every output element is 32 * (4 * 3 + 5 * 6 + 6 * 9) = 3072.
    let left = (0..128 * 96).map(|index| (index / 96 / 64 * 3 + index % 96 / 32 + 1) as f32).collect();
    let right = (0..96 * 192).map(|index| (index / 192 / 32 * 3 + index % 192 / 64 + 1) as f32).collect();
    let inputs = vec![Array::matrix(128, 96, left)?, Array::matrix(96, 192, right)?];
    let products = selected_blocks_product()?.interpret(inputs, 1)?;
    assert_eq!(products, [Array::matrix(64, 64, vec![3072.0f32; 64 * 64])?]);

    // Every element of the right matrix is 1, so each output element sums the 32 entries of one left row.
    let left = Array::matrix(16, 32, (0..16 * 32).map(|index| (index / 32) as f32).collect())?;
    let right = Array::matrix(32, 16, vec![1.0f32; 32 * 16])?;
    let product = blocked_product::<4, _>(&left, &right)?;
    let expected = (0..16 * 16).map(|index| 32.0 * (index / 16) as f32).collect::<Vec<_>>();
    assert_eq!(product.elements::<f32>()?, expected);

    // Row `r` of the 101 rows is `[1, r]` with weight 2, so the sums are 2 * 101 = 202 and 2 * (0 + ... + 100) = 10100.
    let matrix = Array::matrix(101, 2, (0..101).flat_map(|row| [1.0f32, row as f32]).collect())?;
    let weights = Array::vector(vec![2.0f32; 101])?;
    assert_eq!(weighted_column_sums(&matrix, &weights)?, Array::vector(vec![202.0f32, 10100.0])?);

    Ok(())
}
