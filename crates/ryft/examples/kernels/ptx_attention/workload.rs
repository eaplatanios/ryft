//! Shapes, launch grids and tensor maps of one attention workload.
//!
//! [`Workload`] is the single source of every number that the kernels, the launches and the tests share. The choices
//! that depend on the sequence length are the ones that FlashAttention-4 makes on B200 for 32 query heads, eight
//! key/value heads and 128 channels:
//!
//! | Tokens | Heads in One Forward Section | Query Heads in One Backward Row Axis |
//! | -----: | ---------------------------: | -----------------------------------: |
//! |  2,048 |                            8 |                                    2 |
//! |  8,192 |                            8 |                                    2 |
//! | 32,768 |                            2 |                                    1 |
//!
//! Forward blocks visit the longest rows of all heads in a section before shorter ones, so the last blocks to finish
//! are short. A section holds as many heads as have keys and values that fit into the L2 cache together. The backward
//! pass can interleave the rows of neighboring query heads, which reads the shared keys and values less often.

use std::error::Error;

use ryft::cuda::kernels::ptx::Coordinate;
use ryft::cuda::{
    CudaDevicePointer, CudaScalarType, CudaTensorMapL2Promotion, CudaTensorMapLayout, CudaTensorMapSwizzle,
};

/// Channels of one head.
pub(super) const CHANNELS: u32 = 128;

/// Query heads that share one key/value head.
pub(super) const HEADS_PER_GROUP: u32 = 4;

/// Rows of one accumulation tile.
pub(super) const TILE_ROWS: u32 = 128;

/// Values of one accumulation tile.
pub(super) const TILE_VALUES: u32 = TILE_ROWS * CHANNELS;

/// Tokens that one cluster of two backward blocks covers along the keys.
const CLUSTER_TOKENS: u32 = 2 * TILE_ROWS;

/// L2 cache that the keys and values of one forward section may occupy, in bytes.
const SECTION_BYTES: u32 = 50 << 20;

/// Shape of a causal grouped-query attention problem with one sequence, together with the choices that partition it.
///
/// Both passes work on whole tiles. The constructor rejects lengths that would leave a partial tile, so the kernels
/// need no bounds checks on rows and the workspaces need no padding.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct Workload {
    /// Length of the sequence.
    tokens: u32,

    /// Number of key/value heads.
    key_value_heads: u32,

    /// Number of query heads whose rows the backward pass interleaves.
    pack_factor: u32,
}

impl Workload {
    /// Creates a workload with the backward packing that FlashAttention-4 selects for its length.
    ///
    /// # Errors
    ///
    /// Returns an error for a shape that the kernels do not support.
    pub(super) fn new(
        tokens: u32,
        query_heads: u32,
        key_value_heads: u32,
        channels: u32,
    ) -> Result<Self, Box<dyn Error>> {
        if channels != CHANNELS {
            return Err(format!("the kernels need {CHANNELS} channels for each head, got {channels}").into());
        }

        if !key_value_heads.is_power_of_two() || key_value_heads.checked_mul(HEADS_PER_GROUP) != Some(query_heads) {
            return Err(format!(
                "the kernels need a power of two of key/value heads with {HEADS_PER_GROUP} query heads each, got \
                 {key_value_heads} key/value heads and {query_heads} query heads",
            )
            .into());
        }

        if tokens == 0 || !tokens.is_multiple_of(CLUSTER_TOKENS) {
            return Err(format!("the number of tokens must be a multiple of {CLUSTER_TOKENS}, got {tokens}").into());
        }

        // The kernels index the elements of an array with 32-bit integers.
        if u64::from(tokens) * u64::from(query_heads) * u64::from(channels) > u64::from(u32::MAX) {
            return Err(format!("{tokens} tokens with {query_heads} query heads exceed 32-bit indices").into());
        }

        let pack_factor = if tokens <= 8192 { 2 } else { 1 };
        Ok(Self { tokens, key_value_heads, pack_factor })
    }

    /// Selects how many query heads share one row axis in the backward pass, so tests cover both layouts at each
    /// length.
    ///
    /// # Errors
    ///
    /// Returns an error unless `pack_factor` is 1 or 2.
    #[cfg(test)]
    pub(super) fn with_pack_factor(self, pack_factor: u32) -> Result<Self, Box<dyn Error>> {
        if !matches!(pack_factor, 1 | 2) {
            return Err(format!("the backward kernel packs 1 or 2 query heads, got {pack_factor}").into());
        }

        Ok(Self { pack_factor, ..self })
    }

    /// Returns the length of the sequence.
    pub(super) fn tokens(&self) -> u32 {
        self.tokens
    }

    /// Returns the number of query heads.
    pub(super) fn query_heads(&self) -> u32 {
        self.key_value_heads * HEADS_PER_GROUP
    }

    /// Returns the number of key/value heads.
    pub(super) fn key_value_heads(&self) -> u32 {
        self.key_value_heads
    }

    /// Returns the number of query heads that share one row axis in the backward pass. Row `r` of row head `h` is
    /// token `r / pack_factor` of query head `h * pack_factor + r % pack_factor`.
    pub(super) fn pack_factor(&self) -> u32 {
        self.pack_factor
    }

    /// Returns the number of row axes in the backward pass.
    pub(super) fn row_heads(&self) -> u32 {
        self.query_heads() / self.pack_factor
    }

    /// Returns the number of query rows on each row axis of the backward pass.
    pub(super) fn rows(&self) -> u32 {
        self.tokens * self.pack_factor
    }

    /// Returns the number of key/value heads that the forward pass finishes before it starts on the next ones.
    pub(super) fn forward_section_heads(&self) -> u32 {
        // One token has `BF16` keys and values.
        let head_bytes = u64::from(self.tokens) * u64::from(2 * 2 * CHANNELS);
        let heads = (u64::from(SECTION_BYTES) / head_bytes).max(1);
        self.key_value_heads.min(1 << heads.ilog2())
    }

    /// Returns the forward grid, which has one block for each 64 tokens of a group of query heads.
    pub(super) fn forward_grid(&self) -> [u32; 3] {
        [self.tokens / 64, self.key_value_heads, 1]
    }

    /// Returns the backward grid. Two consecutive blocks along the first axis form a cluster, which owns 256 keys of
    /// one row head.
    pub(super) fn backward_grid(&self) -> [u32; 3] {
        [self.tokens / TILE_ROWS, self.row_heads(), 1]
    }

    /// Returns the grid with one block for each tile of 128 query rows.
    pub(super) fn query_tile_grid(&self) -> [u32; 3] {
        [self.rows() / TILE_ROWS, self.row_heads(), 1]
    }

    /// Returns the grid with one block for each tile of 128 keys.
    pub(super) fn key_tile_grid(&self) -> [u32; 3] {
        [self.tokens / TILE_ROWS, self.key_value_heads, 1]
    }

    /// Describes boxes of `box_rows` rows and 64 channels in an array with the shape of the queries. One row axis
    /// interleaves `packed_heads` query heads, so a box spans `box_rows / packed_heads` tokens.
    pub(super) fn query_map(&self, packed_heads: u32, box_rows: u32) -> CudaTensorMapLayout {
        let row_heads = u64::from(self.query_heads() / packed_heads);
        let (tokens, packed) = (u64::from(self.tokens), u64::from(packed_heads));
        let head_bytes = 2 * u64::from(CHANNELS);
        let token_bytes = u64::from(self.query_heads()) * head_bytes;
        let batch_bytes = tokens * token_bytes;

        if packed_heads == 1 {
            let dimensions = [u64::from(CHANNELS), tokens, row_heads, 1];
            return tensor_map(dimensions, [token_bytes, head_bytes, batch_bytes], [64, box_rows, 1, 1]);
        }

        let dimensions = [u64::from(CHANNELS), packed, tokens, row_heads, 1];
        let strides = [head_bytes, token_bytes, packed * head_bytes, batch_bytes];
        tensor_map(dimensions, strides, [64, packed_heads, box_rows / packed_heads, 1, 1])
    }

    /// Describes boxes of `box_rows` tokens and 64 channels in an array with the shape of the keys.
    pub(super) fn key_value_map(&self, box_rows: u32) -> CudaTensorMapLayout {
        let (tokens, heads) = (u64::from(self.tokens), u64::from(self.key_value_heads));
        let head_bytes = 2 * u64::from(CHANNELS);
        let dimensions = [u64::from(CHANNELS), tokens, heads, 1];
        tensor_map(dimensions, [heads * head_bytes, head_bytes, tokens * heads * head_bytes], [64, box_rows, 1, 1])
    }

    /// Returns the extents of an array, which is contiguous and row-major.
    pub(super) fn shape(&self, array: Array) -> Vec<u32> {
        match array {
            Array::Query | Array::OutputCotangent | Array::Output | Array::QueryCotangent => {
                vec![self.tokens, self.query_heads(), CHANNELS]
            }
            Array::Key | Array::Value | Array::KeyCotangent | Array::ValueCotangent => {
                vec![self.tokens, self.key_value_heads, CHANNELS]
            }
            Array::LogNormalizer => vec![self.query_heads(), self.tokens],
            Array::RowNormalizer | Array::RowSum => vec![self.row_heads(), self.rows()],
            Array::QueryAccumulator => vec![self.row_heads(), self.rows() * CHANNELS],
            Array::KeyAccumulator | Array::ValueAccumulator => vec![self.key_value_heads, self.tokens * CHANNELS],
        }
    }

    /// Returns the row-major position of an entry along the first `N` axes of an array. The position counts blocks of
    /// the remaining axes, so the caller multiplies it by their size and adds the offset within a block.
    #[track_caller]
    pub(super) fn position<I: Coordinate, const N: usize>(&self, array: Array, coordinates: [I; N]) -> I {
        let extents = self.shape(array);
        let mut position = coordinates[0];
        for axis in 1..N {
            position = position * extents[axis] + coordinates[axis];
        }

        position
    }

    /// Returns the size of an array in bytes.
    pub(super) fn size_bytes(&self, array: Array) -> usize {
        self.shape(array).into_iter().map(|extent| extent as usize).product::<usize>() * array.element_bytes()
    }
}

/// Array in device memory that the kernels exchange.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Array {
    /// Queries.
    Query,

    /// Keys.
    Key,

    /// Values.
    Value,

    /// Cotangent of the output, which seeds the backward pass.
    OutputCotangent,

    /// Output of the forward pass.
    Output,

    /// Natural logarithm of the sum of exponentials of each query row, by query head.
    LogNormalizer,

    /// [`Self::LogNormalizer`] in base two and in the row order of the backward pass.
    RowNormalizer,

    /// Sum over the channels of the output times its cotangent for each row of the backward pass.
    RowSum,

    /// `F32` sums of the query cotangent in tiles of 128 rows.
    QueryAccumulator,

    /// `F32` sums of the key cotangent in tiles of 128 tokens.
    KeyAccumulator,

    /// `F32` sums of the value cotangent in tiles of 128 tokens.
    ValueAccumulator,

    /// Cotangent of the queries.
    QueryCotangent,

    /// Cotangent of the keys.
    KeyCotangent,

    /// Cotangent of the values.
    ValueCotangent,
}

impl Array {
    /// All arrays in the order of their declaration.
    pub(super) const ALL: [Self; 14] = [
        Self::Query,
        Self::Key,
        Self::Value,
        Self::OutputCotangent,
        Self::Output,
        Self::LogNormalizer,
        Self::RowNormalizer,
        Self::RowSum,
        Self::QueryAccumulator,
        Self::KeyAccumulator,
        Self::ValueAccumulator,
        Self::QueryCotangent,
        Self::KeyCotangent,
        Self::ValueCotangent,
    ];

    /// Returns the size of one element.
    fn element_bytes(self) -> usize {
        match self {
            Self::Query
            | Self::Key
            | Self::Value
            | Self::OutputCotangent
            | Self::Output
            | Self::QueryCotangent
            | Self::KeyCotangent
            | Self::ValueCotangent => 2,
            Self::LogNormalizer
            | Self::RowNormalizer
            | Self::RowSum
            | Self::QueryAccumulator
            | Self::KeyAccumulator
            | Self::ValueAccumulator => 4,
        }
    }
}

/// Device allocation of every [`Array`].
#[derive(Copy, Clone, Debug)]
pub(super) struct Arrays<'o> {
    /// Start of each allocation in the order of [`Array::ALL`].
    pointers: [CudaDevicePointer<'o>; Array::ALL.len()],
}

impl<'o> Arrays<'o> {
    /// Allocates every array with `allocate`, which receives the size in bytes.
    pub(super) fn new<E>(
        workload: &Workload,
        mut allocate: impl FnMut(usize) -> Result<CudaDevicePointer<'o>, E>,
    ) -> Result<Self, E> {
        let mut pointers = [allocate(workload.size_bytes(Array::ALL[0]))?; Array::ALL.len()];
        for (pointer, array) in pointers.iter_mut().zip(Array::ALL).skip(1) {
            *pointer = allocate(workload.size_bytes(array))?;
        }

        Ok(Self { pointers })
    }

    /// Returns the start of an array.
    pub(super) fn get(&self, array: Array) -> CudaDevicePointer<'o> {
        self.pointers[array as usize]
    }
}

/// Describes boxes of a `BF16` array whose dimensions start with the channels. Each row of a box occupies 128 bytes of
/// shared memory, in which the 16-byte chunks are permuted to spread the rows across the memory banks.
fn tensor_map<const N: usize, const M: usize>(
    dimensions: [u64; N],
    strides: [u64; M],
    extents: [u32; N],
) -> CudaTensorMapLayout {
    CudaTensorMapLayout::new(CudaScalarType::BF16, dimensions, strides, extents)
        .with_swizzle(CudaTensorMapSwizzle::Bytes128)
        .with_l2_promotion(CudaTensorMapL2Promotion::Bytes128)
}

#[cfg(test)]
mod tests {
    use std::array::from_fn;

    use super::*;

    /// Returns the workload of the comparison with FlashAttention-4 for one length.
    fn workload(tokens: u32) -> Workload {
        Workload::new(tokens, 32, 8, 128).unwrap()
    }

    #[test]
    fn test_workload_new() {
        assert_eq!(workload(2048), Workload { tokens: 2048, key_value_heads: 8, pack_factor: 2 });
        assert_eq!(workload(8192), Workload { tokens: 8192, key_value_heads: 8, pack_factor: 2 });
        assert_eq!(workload(32768), Workload { tokens: 32768, key_value_heads: 8, pack_factor: 1 });

        for ((tokens, query_heads, key_value_heads, channels), expected) in [
            ((2048, 32, 8, 64), "the kernels need 128 channels for each head, got 64"),
            (
                (2048, 32, 32, 128),
                "the kernels need a power of two of key/value heads with 4 query heads each, got 32 key/value heads \
                 and 32 query heads",
            ),
            (
                (2048, 24, 6, 128),
                "the kernels need a power of two of key/value heads with 4 query heads each, got 6 key/value heads \
                 and 24 query heads",
            ),
            ((0, 32, 8, 128), "the number of tokens must be a multiple of 256, got 0"),
            ((2176, 32, 8, 128), "the number of tokens must be a multiple of 256, got 2176"),
            ((1 << 20, 32, 8, 128), "1048576 tokens with 32 query heads exceed 32-bit indices"),
        ] {
            let error = Workload::new(tokens, query_heads, key_value_heads, channels).unwrap_err();
            assert_eq!(error.to_string(), expected);
        }
    }

    #[test]
    fn test_workload_with_pack_factor() {
        let workload = workload(2048).with_pack_factor(1).unwrap();
        assert_eq!((workload.row_heads(), workload.rows()), (32, 2048));

        let error = workload.with_pack_factor(4).unwrap_err();
        assert_eq!(error.to_string(), "the backward kernel packs 1 or 2 query heads, got 4");
    }

    #[test]
    fn test_workload_forward_section_heads() {
        assert_eq!([2048, 8192, 32768].map(|tokens| workload(tokens).forward_section_heads()), [8, 8, 2]);

        // The keys and values of a single head can exceed the cache.
        assert_eq!(workload(1 << 18).forward_section_heads(), 1);
    }

    // The grids, tensor maps and shapes below are the ones that FlashAttention-4 passed to the CUDA driver.
    #[test]
    fn test_workload_forward_grid() {
        let grids = [2048, 8192, 32768].map(|tokens| workload(tokens).forward_grid());
        assert_eq!(grids, [[32, 8, 1], [128, 8, 1], [512, 8, 1]]);
    }

    #[test]
    fn test_workload_backward_grid() {
        let grids = [2048, 8192, 32768].map(|tokens| workload(tokens).backward_grid());
        assert_eq!(grids, [[16, 16, 1], [64, 16, 1], [256, 32, 1]]);
    }

    #[test]
    fn test_workload_query_tile_grid() {
        let grids = [2048, 8192, 32768].map(|tokens| workload(tokens).query_tile_grid());
        assert_eq!(grids, [[32, 16, 1], [128, 16, 1], [256, 32, 1]]);
    }

    #[test]
    fn test_workload_key_tile_grid() {
        let grids = [2048, 8192, 32768].map(|tokens| workload(tokens).key_tile_grid());
        assert_eq!(grids, [[16, 8, 1], [64, 8, 1], [256, 8, 1]]);
    }

    #[test]
    fn test_workload_query_map() {
        for (tokens, batch_bytes) in [(2048, 16777216), (8192, 67108864), (32768, 268435456)] {
            let extent = u64::from(tokens);
            assert_eq!(
                workload(tokens).query_map(4, 128),
                tensor_map([128, 4, extent, 8, 1], [256, 8192, 1024, batch_bytes], [64, 4, 32, 1, 1]),
            );
            assert_eq!(
                workload(tokens).query_map(2, 64),
                tensor_map([128, 2, extent, 16, 1], [256, 8192, 512, batch_bytes], [64, 2, 32, 1, 1]),
            );
            assert_eq!(
                workload(tokens).query_map(2, 128),
                tensor_map([128, 2, extent, 16, 1], [256, 8192, 512, batch_bytes], [64, 2, 64, 1, 1]),
            );
            assert_eq!(
                workload(tokens).query_map(1, 64),
                tensor_map([128, extent, 32, 1], [8192, 256, batch_bytes], [64, 64, 1, 1]),
            );
        }
    }

    #[test]
    fn test_workload_key_value_map() {
        for (tokens, batch_bytes) in [(2048, 4194304), (8192, 16777216), (32768, 67108864)] {
            let dimensions = [128, u64::from(tokens), 8, 1];
            assert_eq!(
                workload(tokens).key_value_map(128),
                tensor_map(dimensions, [2048, 256, batch_bytes], [64, 128, 1, 1]),
            );
            assert_eq!(
                workload(tokens).key_value_map(256),
                tensor_map(dimensions, [2048, 256, batch_bytes], [64, 256, 1, 1]),
            );
        }
    }

    #[test]
    fn test_workload_shape() {
        for (tokens, rows, query_values, key_values) in [
            (2048, [16, 4096], [16, 524288], [8, 262144]),
            (8192, [16, 16384], [16, 2097152], [8, 1048576]),
            (32768, [32, 32768], [32, 4194304], [8, 4194304]),
        ] {
            let shapes = Array::ALL.map(|array| workload(tokens).shape(array));
            let (queries, keys) = (vec![tokens, 32, 128], vec![tokens, 8, 128]);
            let expected = [
                queries.clone(),
                keys.clone(),
                keys.clone(),
                queries.clone(),
                queries.clone(),
                vec![32, tokens],
                rows.to_vec(),
                rows.to_vec(),
                query_values.to_vec(),
                key_values.to_vec(),
                key_values.to_vec(),
                queries,
                keys.clone(),
                keys,
            ];
            assert_eq!(shapes, expected);
        }
    }

    #[test]
    fn test_workload_position() {
        let workload = workload(2048);
        assert_eq!(workload.position(Array::Query, [3]), 3);
        assert_eq!(workload.position(Array::Query, [3, 2]), 3 * 32 + 2);
        assert_eq!(workload.position(Array::Query, [3, 2, 1]), (3 * 32 + 2) * 128 + 1);
        assert_eq!(workload.position(Array::LogNormalizer, [3, 2]), 3 * 2048 + 2);
    }

    #[test]
    fn test_workload_size_bytes() {
        assert_eq!(workload(32768).size_bytes(Array::Query), 256 << 20);
        assert_eq!(workload(32768).size_bytes(Array::LogNormalizer), 4 << 20);
        assert_eq!(workload(32768).size_bytes(Array::KeyAccumulator), 128 << 20);
    }

    #[test]
    fn test_array_all() {
        // `Arrays::get` uses the declaration order as its index.
        assert_eq!(Array::ALL.map(|array| array as usize), from_fn(|index| index));
    }
}
