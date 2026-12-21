//! Packs the collective benchmark's resident matrices before upload. The tiled controls use consecutive row-major
//! rectangles. The three-stage product instead groups eight contraction elements together for each row or column.
//! Its inline dot reconstructs the two logical matrices from those groups.

use std::sync::Arc;
use std::thread;

use ryft_core::{
    Array, ArrayAddressing, ArrayType, DataType, MAX_DIMENSION_EXTENT, Memory, ProgramError, TypeError, Typed,
};
use ryft_macros::kernel;

/// Packs a host matrix into consecutive row-major tiles before upload. Use this for a matrix reused across calls when
/// the kernel reads the same rectangles repeatedly. Packing copies the elements once. It preserves their encodings and
/// adds no padding.
///
/// For an `[M, N]` matrix and `[H, W]` tiles, the result has shape `[M * (N / W), W]`. Tile `[i, j]` starts at row
/// `(i * (N / W) + j) * H`. For example, pack a right operand with `H = M` to make each group of `W` columns
/// contiguous. A kernel with `block = [M, W], index = [column, 0]` then sees one such group per output column tile.
///
/// # Errors
///
/// Returns a [`ProgramError`] if `matrix` is not a non-empty rank-2 array in default memory without explicit layout or
/// sharding, if `tile` does not partition it exactly into non-empty tiles, or if the packed extent exceeds the
/// dimension limit.
pub(super) fn pack_matrix_tiles(matrix: &Array, tile: [usize; 2]) -> Result<Array, ProgramError> {
    let input = matrix.r#type();
    let [rows, columns] = matrix_dimensions(&input, tile)?;
    let [height, width] = tile;

    let packed_rows = rows
        .checked_mul(columns / width)
        .filter(|&extent| extent <= MAX_DIMENSION_EXTENT)
        .ok_or_else(|| TypeError::invalid("packed matrix exceeds the maximum dimension extent"))?;
    if width == columns {
        return Ok(matrix.clone());
    }

    // Each row and tile fits in the existing dense array. Copy contiguous row segments without decoding scalars.
    let element = ArrayAddressing::element_byte_width_for_data_type(input.data_type());
    let output = ArrayType::new_static(input.data_type(), [packed_rows, width]);
    if element == 0 {
        return Array::new(output, vec![]);
    }
    let row = columns * element;
    let span = width * element;
    let mut packed = Vec::with_capacity(matrix.storage_bytes().len());
    for group in matrix.storage_bytes().chunks(height * row) {
        for column in (0..row).step_by(span) {
            for source in group.chunks(row) {
                packed.extend_from_slice(&source[column..column + span]);
            }
        }
    }

    // Exact tiling permutes whole elements of the dense input. The output has the same byte count, no holes and the
    // same validated element encodings, so it needs no second element-by-element validation pass.
    Ok(Array::new_unchecked(output, Arc::new(packed)))
}

/// Packs a `BF16` matrix for [`panel_dot`]. To compute a product of shape `[M, N]` with contraction extent `K`, pack
/// the left-hand side input `[M, K]` with `transpose = false`. Pack the right-hand side input `[K, N]` with
/// `transpose = true`. This produces shapes `[M / 128, K / 128, 16384]` and `[N / 128, K / 128, 16384]`. Both use a
/// single pass over the host data, preserving the original element bits and adding no padding.
///
/// Each entry on the first two axes stores one flattened `128 × 128` tile. Within that tile, the element in row (or
/// output column) `i` at contraction index `k` has coordinates `[k / 8, i, k % 8]` in the shape `[16, 128, 8]`. Packing
/// costs one copy per matrix, so reuse the packed arrays across calls where possible. For large inputs, packing can use
/// up to eight host threads, including the caller. Each thread packs whole panels. If no worker threads are available,
/// packing completes on the calling thread.
///
/// # Errors
///
/// Returns a [`ProgramError`] unless the input is a rank-2 `BF16` array in default memory without explicit layout or
/// sharding, and both extents are positive multiples of 128.
pub(super) fn pack_matrix_panels(matrix: &Array, transpose: bool) -> Result<Array, ProgramError> {
    let input = matrix.r#type();
    let [rows, columns] = matrix_dimensions(&input, [128, 128])?;
    if input.data_type() != DataType::BF16 {
        return Err(TypeError::invalid("matrix panels require a `BF16` input").into());
    }

    // Each group contains eight consecutive two-byte encodings along the contraction dimension.
    let (elements, _) = matrix.storage_bytes().as_chunks::<2>();
    let [panels, depth] = if transpose { [columns, rows] } else { [rows, columns] };
    let mut packed = vec![[[0u8; 2]; 8]; elements.len() / 8];

    // Avoid spawning workers for less than 4 MiB per thread. Each destination slice owns all the tiles of its rows (or
    // columns), so neither the transpose nor the final flattening needs a merge buffer.
    let workers = (matrix.storage_bytes().len() / (4 * 1024 * 1024)).min(8).min(panels / 128);
    let workers =
        if workers > 1 { workers.min(thread::available_parallelism().map_or(1, |count| count.get())) } else { 1 };
    let fill = |start, output: &mut [[[u8; 2]; 8]]| {
        fill_panels(elements, output, start, columns, depth, transpose);
    };
    if workers == 1 {
        fill(0, &mut packed);
    } else {
        let count = (panels / 128).div_ceil(workers);
        let result = thread::scope(|scope| {
            let mut chunks = packed.chunks_mut(count * 128 * depth / 8);
            let first = chunks.next().unwrap();
            for (i, chunk) in chunks.enumerate() {
                thread::Builder::new().spawn_scoped(scope, move || fill((i + 1) * count, chunk))?;
            }
            fill(0, first);
            std::io::Result::Ok(())
        });

        // A platform can advertise several CPUs but deny thread creation. The scope has joined any workers that did
        // start, so the caller can safely repeat the copy.
        if result.is_err() {
            fill(0, &mut packed);
        }
    }

    let output = ArrayType::new_static(DataType::BF16, [panels / 128, depth / 128, 16384]);

    // The complete tiles partition the input, so flattening yields the exact dense storage for the new shape.
    Ok(Array::new_unchecked(output, Arc::new(packed.into_flattened().into_flattened())))
}

/// Multiplies two tiles from [`pack_matrix_panels`] inside a [`kernel`]. Load a `[1, 1, 16384]` tile from each input at
/// the same contraction index. The result is a `[128, 128]` tile of `F32` values. Adding these results in order keeps
/// the accumulation within each dot separate from the sum across tiles.
///
/// # Errors
///
/// Propagates a [`ProgramError`] if the staged reshapes, transposes or dot product fail.
#[kernel(inline, crate = "ryft_kernels")]
pub(super) fn panel_dot(left: &Array, right: &Array) -> Array {
    let rows = left.reshape([16, 128, 8]).transpose([1, 0, 2]).reshape([128, 128]);
    let columns = right.reshape([16, 128, 8]).transpose([0, 2, 1]).reshape([128, 128]);
    rows.dot::<f32>(columns)
}

/// Copies consecutive panels beginning at `start` into the destination in contraction order.
fn fill_panels(
    elements: &[[u8; 2]],
    output: &mut [[[u8; 2]; 8]],
    start: usize,
    columns: usize,
    depth: usize,
    transpose: bool,
) {
    for (index, panel) in output.chunks_exact_mut(128 * depth / 8).enumerate() {
        let base = (start + index) * 128;
        let (slices, _) = panel.as_chunks_mut::<128>();
        if transpose {
            // Read adjacent columns from eight rows together without allocating a transposed matrix.
            for (group, slice) in elements.chunks_exact(8 * columns).zip(slices) {
                let strips: [&[[u8; 2]; 128]; 8] = std::array::from_fn(|row| {
                    let offset = row * columns + base;
                    group[offset..offset + 128].try_into().unwrap()
                });
                for (i, value) in slice.iter_mut().enumerate() {
                    *value = strips.map(|strip| strip[i]);
                }
            }
        } else {
            let rows = &elements[base * columns..(base + 128) * columns];
            for (i, slice) in slices.iter_mut().enumerate() {
                for (row, value) in rows.chunks_exact(columns).zip(slice) {
                    *value = row[i * 8..i * 8 + 8].try_into().unwrap();
                }
            }
        }
    }
}

/// Checks that row-major packing can move complete tiles without padding or changing placement.
fn matrix_dimensions(input: &ArrayType, tile: [usize; 2]) -> Result<[usize; 2], ProgramError> {
    if input.layout().is_some() || input.sharding().is_some() || input.memory() != Memory::Device {
        return Err(TypeError::invalid("matrix packing requires default memory and no layout or sharding").into());
    }
    let dimensions = input.static_dimensions().unwrap();
    let [rows, columns] = dimensions[..] else {
        return Err(TypeError::invalid("matrix packing requires a rank-two input").into());
    };
    let [height, width] = tile;
    if rows == 0
        || columns == 0
        || height == 0
        || width == 0
        || !rows.is_multiple_of(height)
        || !columns.is_multiple_of(width)
    {
        return Err(TypeError::invalid("matrix packing requires a non-empty matrix of complete tiles").into());
    }
    Ok([rows, columns])
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{Layout, StridedLayout, bf16};

    use super::*;

    #[test]
    fn test_pack_matrix_tiles() {
        let matrix = Array::matrix(4, 6, (0u16..24).collect()).unwrap();
        let expected = vec![0u16, 1, 2, 6, 7, 8, 3, 4, 5, 9, 10, 11, 12, 13, 14, 18, 19, 20, 15, 16, 17, 21, 22, 23];
        assert_eq!(pack_matrix_tiles(&matrix, [2, 3]), Array::matrix(8, 3, expected));
        assert_eq!(pack_matrix_tiles(&matrix, [1, 6]), Ok(matrix.clone()));
        let zero = Array::new(ArrayType::new_static(DataType::Zero, [2, 4]), vec![]).unwrap();
        assert_eq!(pack_matrix_tiles(&zero, [2, 2]), Array::new(ArrayType::new_static(DataType::Zero, [4, 2]), vec![]));

        let error =
            ProgramError::from(TypeError::invalid("matrix packing requires a non-empty matrix of complete tiles"));
        for tile in [[0, 3], [2, 0], [3, 2], [2, 4]] {
            assert_eq!(pack_matrix_tiles(&matrix, tile).unwrap_err(), error);
        }
        assert_eq!(pack_matrix_tiles(&Array::matrix::<u8>(0, 2, vec![]).unwrap(), [1, 2]).unwrap_err(), error);
        assert_eq!(
            pack_matrix_tiles(&Array::scalar(1u8).unwrap(), [1, 1]),
            Err(TypeError::invalid("matrix packing requires a rank-two input").into()),
        );
        let layout = Layout::Strided(StridedLayout::new(vec![8, 2]));
        let matrix = Array::uninitialized(ArrayType::new_static(DataType::U8, [2, 4]).with_layout(layout)).unwrap();
        assert_eq!(
            pack_matrix_tiles(&matrix, [2, 2]),
            Err(TypeError::invalid("matrix packing requires default memory and no layout or sharding").into()),
        );
    }

    #[test]
    fn test_pack_matrix_panels() {
        // Include every bit pattern and cross a tile boundary on both axes of a rectangular input.
        let matrix =
            Array::matrix(256, 384, (0..256 * 384).map(|index| bf16::from_bits(index as u16)).collect()).unwrap();
        for (transpose, shape) in [(false, [2, 3, 16384]), (true, [3, 2, 16384])] {
            let packed = pack_matrix_panels(&matrix, transpose).unwrap();
            assert_eq!(*packed.r#type(), ArrayType::new_static(DataType::BF16, shape));
            // The last worker can start at a non-zero panel in either orientation.
            let mut last = vec![[[0u8; 2]; 8]; shape[1] * 16384 / 8];
            let (input, _) = matrix.storage_bytes().as_chunks::<2>();
            fill_panels(input, &mut last, shape[0] - 1, 384, shape[1] * 128, transpose);
            assert!(packed.storage_bytes().ends_with(last.as_flattened().as_flattened()));
            for (index, value) in packed.elements::<bf16>().unwrap().into_iter().enumerate() {
                let tile = index / 16384;
                let outer = tile / shape[1] * 128 + index / 8 % 128;
                let inner = tile % shape[1] * 128 + index / 1024 % 16 * 8 + index % 8;
                let (row, column) = if transpose { (inner, outer) } else { (outer, inner) };
                assert_eq!(value.to_bits(), (row * 384 + column) as u16);
            }
        }

        let incomplete = Array::uninitialized(ArrayType::new_static(DataType::BF16, [128, 127])).unwrap();
        assert_eq!(
            pack_matrix_panels(&incomplete, true),
            Err(TypeError::invalid("matrix packing requires a non-empty matrix of complete tiles").into()),
        );
        let integers = Array::uninitialized(ArrayType::new_static(DataType::U16, [128, 128])).unwrap();
        assert_eq!(
            pack_matrix_panels(&integers, false),
            Err(TypeError::invalid("matrix panels require a `BF16` input").into()),
        );
    }

    #[test]
    fn test_panel_dot() {
        #[kernel(crate = "ryft_kernels")]
        fn product(
            #[input(data_type = BF16, rank = 3)] left: &Array,
            #[input(data_type = BF16, rank = 3)] right: &Array,
            #[output(data_type = F32, shape = [128, 128])] output: &mut Array,
        ) {
            output.store(panel_dot(left.load(), right.load()));
        }

        // Select the following row with wraparound. Both transposes and the order within each group matter.
        let mut left = vec![bf16::from_f32(0.0); 16384];
        for row in 0..128 {
            left[row * 128 + (row + 1) % 128] = bf16::from_f32(1.0);
        }
        let mut values = (0..16384).map(|index| (index / 128 - index % 128) as f32).collect::<Vec<_>>();
        let left = Array::matrix(128, 128, left).unwrap();
        let right = Array::matrix(128, 128, values.iter().copied().map(bf16::from_f32).collect()).unwrap();
        let rows = pack_matrix_panels(&left, false).unwrap();
        let columns = pack_matrix_panels(&right, true).unwrap();

        values.rotate_left(128);
        assert_eq!(product(&rows, &columns), Ok(Array::matrix(128, 128, values).unwrap()));
    }
}
