//! Bindings of the backward pass.

use ryft::cuda::kernels::ptx::{Elementwise, ElementwiseArithmetic, ElementwiseSource, Pair, Value};
use ryft::kernels::{KernelOperation, KernelParameterAccess, VerifiedKernel};
use ryft::{ArrayOperation, ComparisonDirection, DataType, InstructionId, ValueId};

use super::super::backward::{self, BackwardFormulas, CLUSTER_KEYS, Dimension, Operand, Product, ScorePosition};
use super::super::dataflow::{Affine, Dataflow, Result, mismatch, one};
use super::super::definitions::BACKWARD_PARAMETERS;
use super::super::postprocess::TileOrder;
use super::super::workload::{self, Array, CHANNELS, HEADS_PER_GROUP, TILE_ROWS, TILE_VALUES, Workload};
use super::{
    MATRIX_AXES, Window, bind_length, compared, comparison, cover, in_front_of_length, is_product, matrix_windows,
    sampled_visits, validate_product, validate_signature, validate_window,
};

/// Number of matrices that the products of a visit read.
const OPERANDS: usize = Operand::ScoreCotangent as usize + 1;

/// Axes of a value with one element for each query row.
const ROW_AXES: [Option<usize>; 2] = [None, Some(1)];

/// Formulas and mask of a backward definition whose other parts match the schedule of the PTX kernel.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct BackwardBindings {
    /// Probability of a visible key from its score and the normalizer of the query row.
    probability: Elementwise,

    /// Cotangent of a score from its probability, the cotangent of the probability and the row sum.
    score_cotangent: Elementwise,

    /// Boundary between the hidden and the visible query rows of each key for a causal mask.
    mask: Option<Mask>,
}

impl BackwardBindings {
    /// Matches a definition with the parameters [`BACKWARD_PARAMETERS`] against the schedule of a workload.
    ///
    /// For [`workload::Mask::Lengths`], the schedule omits each cluster without tokens. All of its keys are hidden, so
    /// the definition only adds products with a probability of zero there.
    ///
    /// # Errors
    ///
    /// Returns an error that names the first part of the definition that the schedule does not implement.
    pub(crate) fn new(kernel: VerifiedKernel<'_>, workload: &Workload) -> Result<Self> {
        let mut flow = Dataflow::new(kernel)?;
        let subgroups = HEADS_PER_GROUP / workload.pack_factor();
        let grid = [workload.key_value_heads(), subgroups, workload.tokens() / CLUSTER_KEYS];
        let access = KernelParameterAccess::ReadWrite;
        bind_length(&mut flow, workload)?;
        validate_signature(&flow, workload, &grid, &BACKWARD_PARAMETERS, 6, access)?;
        let (updates, mut windows) = updates(&mut flow)?;
        let (products, operands) = products(&mut flow, updates)?;

        // Both roundings happen where the schedule stores a matrix. The score cotangent uses the exact probability.
        let probability = flow.rounded(operands[Operand::Probability as usize])?;
        let score_cotangent = flow.rounded(operands[Operand::ScoreCotangent as usize])?;
        let score = flow.output(products[Product::Score as usize]);
        let probability_cotangent = flow.output(products[Product::ProbabilityCotangent as usize]);

        // The probability needs one of the two statistics of a row. The other one is the row sum.
        let loads = flow.instructions(flow.body(), |operation| matches!(operation, KernelOperation::TileLoad(_)));
        let (normalizers, row_sums) = loads
            .into_iter()
            .filter(|load| flow.shape(flow.output(*load)).is_some_and(|(data_type, _)| data_type == DataType::F32))
            .partition::<Vec<_>, _>(|load| flow.depends(probability, flow.output(*load), &products));
        let (normalizer, row_sum) = (one(normalizers, "normalizer")?, one(row_sums, "row sum")?);

        let comparison =
            flow.find(flow.body(), "mask", |operation, _| matches!(operation, ArrayOperation::Compare(_)))?;
        let boundary = match workload.mask() {
            workload::Mask::Causal => Boundary::Row(Mask::new(&mut flow, comparison, workload)?),
            workload::Mask::Lengths { .. } => {
                Boundary::Length(in_front_of_length(&mut flow, comparison, &[0], [CLUSTER_KEYS, TILE_ROWS])?)
            }
        };

        let sources = [score, flow.output(normalizer), flow.output(comparison)];
        let probability_formula = probability_formula(&mut flow, sources, probability)?;
        let sources = [probability, probability_cotangent, flow.output(row_sum)];
        let score_cotangent = score_cotangent_formula(&mut flow, sources, score_cotangent)?;

        let visits = match workload.mask() {
            workload::Mask::Causal => flow.visits()?,
            workload::Mask::Lengths { .. } => {
                flow.visits_for_length(|_, length| backward::sequence_visits(workload, length))?
            }
        };

        windows.push(Window::new(&mut flow, normalizer, [1, TILE_ROWS], Array::RowNormalizer, &BACKWARD_PARAMETERS)?);
        windows.push(Window::new(&mut flow, row_sum, [1, TILE_ROWS], Array::RowSum, &BACKWARD_PARAMETERS)?);

        // Row `r` of a packed block already is token `r / pack_factor` of query head `r % pack_factor`.
        let packed = Some([TILE_ROWS / workload.pack_factor(), CHANNELS * workload.pack_factor()]);
        let matrices = [
            (Array::Query, operands[Operand::Query as usize], packed),
            (Array::OutputCotangent, operands[Operand::OutputCotangent as usize], packed),
            (Array::Key, operands[Operand::Key as usize], None),
            (Array::Value, operands[Operand::Value as usize], None),
        ];

        windows.extend(matrix_windows(&mut flow, &BACKWARD_PARAMETERS, &matrices)?);

        flow.finish()?;
        validate_points(&flow, workload, visits, &windows, &boundary)?;
        let mask = match boundary {
            Boundary::Row((mask, _)) => Some(mask),
            Boundary::Length(_) => None,
        };

        Ok(Self { probability: probability_formula, score_cotangent, mask })
    }
}

impl BackwardFormulas for BackwardBindings {
    fn first_visible_row<'k>(&self, position: ScorePosition<'k>) -> Value<'k, i32> {
        // The difference wraps around for negative rows, like the constants.
        let mask = self.mask.expect("only a causal mask depends on the row");
        let [tile_keys, key_rows, tile_rows, offset] =
            [mask.key_tile / mask.key_row, mask.key_row, mask.query_tile, mask.offset].map(|value| value as u32);
        let key = (position.key_tile() * tile_keys + position.key_row()) * key_rows;
        let first_row = key - position.query_tile() * tile_rows;
        if offset == 0 { first_row.reinterpret() } else { (first_row + offset).reinterpret() }
    }

    fn probability<'k>(&self, scores: Value<'k, Pair<f32>>, normalizers: Value<'k, Pair<f32>>) -> Value<'k, Pair<f32>> {
        self.probability.evaluate(&[scores, normalizers])
    }

    fn score_cotangent<'k>(
        &self,
        probabilities: Value<'k, Pair<f32>>,
        products: Value<'k, Pair<f32>>,
        row_sums: Value<'k, Pair<f32>>,
    ) -> Value<'k, Pair<f32>> {
        self.score_cotangent.evaluate(&[probabilities, products, row_sums])
    }
}

/// Condition for visible keys in a definition.
#[derive(Copy, Clone, Debug)]
enum Boundary {
    /// Boundary that depends on the query row. The second value is the first visible row as a function of the grid and
    /// the visit.
    Row((Mask, Affine)),

    /// Length of the sequence. The value contains the positions of the keys.
    Length(Affine),
}

/// Boundary between hidden and visible query rows as a function of the [`ScorePosition`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct Mask {
    /// Packed rows from one tile of keys to the next.
    key_tile: i64,

    /// Packed rows from one key to the next. It divides [`Self::key_tile`].
    key_row: i64,

    /// Packed rows from one tile of query rows to the next.
    query_tile: i64,

    /// First visible row of the first key.
    offset: i64,
}

impl Mask {
    /// Matches a comparison of key rows with query rows, and covers it. The second result is the first visible row as
    /// a function of the grid and the visit.
    fn new(flow: &mut Dataflow, id: InstructionId, workload: &Workload) -> Result<(Self, Affine)> {
        // A key is visible from the row on that equals its position, or from the next one on.
        let offset = match comparison(flow, id) {
            Some(ComparisonDirection::LessThanOrEqual) => 0,
            Some(ComparisonDirection::LessThan) => 1,
            _ => return Err(flow.unsupported(id, "keys that are visible from some query row on")),
        };

        flow.claim(id)?;
        let shape = [CLUSTER_KEYS, TILE_ROWS];
        let (keys, queries) = (compared(flow, id, 0, &[0], shape)?, compared(flow, id, 1, &[1], shape)?);

        // The visit is the distance of the query tile from the first one of the cluster.
        let first_tile = Affine::constant(offset) + keys - queries.without(Affine::ELEMENT);
        let (tile, visit) = (first_tile.coefficient(Affine::VISIT - 1), first_tile.coefficient(Affine::VISIT));
        let this = Self {
            key_tile: tile - visit * i64::from(backward::masked_visits(workload)),
            key_row: first_tile.coefficient(Affine::ELEMENT),
            query_tile: -visit,
            offset: first_tile.at(&[0; Affine::VARIABLES]),
        };

        let rows = [this.key_tile, this.key_row, this.query_tile];
        if queries.coefficient(Affine::ELEMENT) != 1
            || [0, 1].iter().any(|head| first_tile.coefficient(*head) != 0)
            || rows.iter().any(|rows| *rows <= 0)
            || this.key_tile % this.key_row != 0
        {
            return Err(flow.unsupported(id, "a boundary that only depends on the key and the query row"));
        }
        Ok((this, first_tile))
    }

    /// Returns the first visible row.
    fn at(&self, key_tile: u32, key_row: u32, query_tile: u32) -> i64 {
        let [key_tile, key_row, query_tile] = [key_tile, key_row, query_tile].map(i64::from);
        key_tile * self.key_tile + key_row * self.key_row - query_tile * self.query_tile + self.offset
    }
}

/// Follows the three accumulations of a backward definition from their stores to the products. Returns the products
/// for the cotangents of the queries, keys and values, and the windows of the accumulators.
fn updates(flow: &mut Dataflow) -> Result<([InstructionId; 3], Vec<Window>)> {
    let is_update =
        |operation: &KernelOperation| matches!(operation, KernelOperation::TileStore(store) if store.is_reduction());

    // The query cotangent leaves the loop in every visit. The other two leave it after the last one.
    let query_store = one(flow.instructions(flow.body(), is_update), "store of the query cotangent")?;
    let stores = flow.instructions(flow.entry(), is_update);
    let [first_store, second_store] = stores[..] else {
        return Err(mismatch("entry region", "one store for each of the key and value cotangents"));
    };

    let mut follow = |store: InstructionId, order: TileOrder| {
        let (value, positions) = flow.arrangement(flow.input(store, 3))?;
        validate_order(&positions, order).ok_or_else(|| {
            flow.unsupported(store, "a product with channels in its columns, in the order of the tile")
        })?;

        let value = match flow.carry(value) {
            Some(carry) => flow.accumulated(carry)?,
            None => value,
        };

        let product = flow.producer(value).ok_or_else(|| flow.unsupported(store, "a matrix product"))?;
        if product.region() != flow.body() || !is_product(flow, product) {
            return Err(flow.unsupported(product, "a matrix product of the visit"));
        }

        Ok(product)
    };

    let query = follow(query_store, TileOrder::Pair)?;
    let (first, second) = (follow(first_store, TileOrder::Block)?, follow(second_store, TileOrder::Block)?);

    // The query and the key cotangent multiply the same score cotangents.
    let first_is_key = flow.input(first, 0) == flow.input(query, 0);
    let ((key, key_store), (value, value_store)) = if first_is_key {
        ((first, first_store), (second, second_store))
    } else {
        ((second, second_store), (first, first_store))
    };

    let windows = vec![
        Window::new(flow, query_store, [TILE_ROWS, CHANNELS], Array::QueryAccumulator, &BACKWARD_PARAMETERS)?,
        Window::new(flow, key_store, [CLUSTER_KEYS, CHANNELS], Array::KeyAccumulator, &BACKWARD_PARAMETERS)?,
        Window::new(flow, value_store, [CLUSTER_KEYS, CHANNELS], Array::ValueAccumulator, &BACKWARD_PARAMETERS)?,
    ];

    Ok(([query, key, value], windows))
}

/// Assigns the products of a visit to the ones of the schedule, starting from the result of [`updates`]. Returns the
/// products in the order of [`Product::ALL`] and their matrices in the order of [`Operand`].
fn products(
    flow: &mut Dataflow,
    [query, key, value]: [InstructionId; 3],
) -> Result<([InstructionId; Product::ALL.len()], [ValueId; OPERANDS])> {
    let candidates = flow.instructions(flow.body(), |_| true).into_iter().filter(|id| is_product(flow, *id));

    // The other two products feed these three. The scores are the product of the keys and queries.
    let factors = [flow.input(query, 1), flow.input(key, 1)];
    let (scores, others) = candidates
        .filter(|candidate| ![query, key, value].contains(candidate))
        .partition::<Vec<_>, _>(|candidate| [0, 1].map(|position| flow.input(*candidate, position)) == factors);
    let products =
        [one(scores, "product of the keys and queries")?, one(others, "product of the values")?, value, key, query];

    let mut operands = [None; OPERANDS];
    for (product, id) in Product::ALL.into_iter().zip(products) {
        let (left, right, contracted) = product.operands();
        let shapes = [left, right].map(|operand| operand.dimensions().map(Dimension::extent));
        let axes = [left, right].map(|operand| usize::from(operand.dimensions()[0] != contracted));
        validate_product(flow, id, shapes, axes)?;
        flow.claim(id)?;

        for (position, operand) in [left, right].into_iter().enumerate() {
            let value = flow.input(id, position);
            if *operands[operand as usize].get_or_insert(value) != value {
                return Err(flow.unsupported(id, format!("the same {operand:?} matrix in all products")));
            }
        }
    }

    Ok((products, operands.map(|operand| operand.expect("the products use every operand"))))
}

/// Returns `Some` if the elements of a value in row-major order fill consecutive accumulation tiles in the given
/// order. `positions` contains the row-major position in the matrix for each element of the tiles.
fn validate_order(positions: &[u32], order: TileOrder) -> Option<()> {
    let matches = |(index, position): (u32, &u32)| {
        let (row, column) = (position / CHANNELS, position % CHANNELS);
        let offset = order.row_offset(row % TILE_ROWS) + order.column_offset(column);
        row / TILE_ROWS * TILE_VALUES + offset == index
    };

    (0..).zip(positions).all(matches).then_some(())
}

/// Compares the visits, windows and mask of a backward definition with the schedule at every point of the grid.
fn validate_points(
    flow: &Dataflow,
    workload: &Workload,
    visits: Affine,
    windows: &[Window],
    boundary: &Boundary,
) -> Result<()> {
    let index = |value: u32| i64::from(value);
    let subgroups = HEADS_PER_GROUP / workload.pack_factor();
    for cluster in 0..workload.tokens() / CLUSTER_KEYS {
        for row_head in 0..workload.row_heads() {
            let mut point = [0; Affine::VARIABLES];
            point[..3].copy_from_slice(&[row_head / subgroups, row_head % subgroups, cluster].map(index));
            let head = backward::key_value_head(workload, row_head);
            let start = [backward::key_token(cluster, 0), head * CHANNELS];

            for (parameter, array) in BACKWARD_PARAMETERS.into_iter().enumerate() {
                let tile = matches!(array, Array::Key | Array::Value).then_some((start, [CLUSTER_KEYS, CHANNELS]));
                validate_window(flow, workload, parameter, array, &point[..3], tile)?;
            }

            // Each block adds to its own tile, so both tiles of a cluster have to be neighbors.
            let tiles = [0, 1].map(|rank| backward::key_accumulator_tile(workload, cluster, row_head, rank));
            if tiles[1] != tiles[0] + 1 {
                return Err(mismatch("window", "neighboring tiles for the blocks of a cluster"));
            }

            let samples = match boundary {
                Boundary::Row(_) => {
                    let count = backward::visits(workload, cluster);
                    (0..count).map(|visit| [count, visit]).collect()
                }
                Boundary::Length(_) => sampled_visits(2, workload.rows() / TILE_ROWS),
            };

            for [count, visit] in samples {
                (point[Affine::VISITS], point[Affine::VISIT]) = (index(count), index(visit));
                if visits.at(&point) != index(count) {
                    return Err(mismatch("loop", "the visits of the cluster"));
                }

                let query_tile = backward::query_tile(workload, cluster, visit);
                for window in windows {
                    let start = match window.array {
                        Array::Query | Array::OutputCotangent => {
                            let token = backward::query_token(workload, query_tile, 0);
                            (token * workload.query_heads() + row_head * workload.pack_factor()) * CHANNELS
                        }
                        Array::RowNormalizer | Array::RowSum => {
                            backward::statistics_row(workload, row_head, query_tile)
                        }
                        Array::QueryAccumulator => {
                            backward::query_accumulator_tile(workload, row_head, query_tile) * TILE_VALUES
                        }
                        _ => tiles[0] * TILE_VALUES,
                    };

                    // A block that crosses the right edge would continue in the next row of the array.
                    if window.start.at(&point) != index(start) || window.column.at(&point) > window.last_column {
                        return Err(mismatch("window", format!("the rows of the visit in {:?}", window.array)));
                    }
                }

                if !flow.is_exact(&point) {
                    return Err(mismatch("window", "complete tiles and indices that do not wrap around"));
                }

                let (mask, boundary) = match boundary {
                    Boundary::Row(boundary) => boundary,
                    Boundary::Length(keys) if keys.at(&point) == index(backward::key_token(cluster, 0)) => continue,
                    Boundary::Length(_) => {
                        return Err(mismatch("mask", "the positions of the keys in the sequence"));
                    }
                };

                // The schedule does not evaluate the mask after the first visits. The boundary is linear in the key.
                for key_row in [0, CLUSTER_KEYS - 1] {
                    point[Affine::ELEMENT] = index(key_row);
                    let first = boundary.at(&point);
                    let visible = visit < backward::masked_visits(workload) || first <= 0;
                    if first != mask.at(cluster, key_row, query_tile) || !visible {
                        return Err(mismatch("mask", "visible keys after the first visits"));
                    }

                    // The schedule also subtracts the position of a row in the tile.
                    if first.abs() > i64::from(i32::MAX) - index(TILE_ROWS) {
                        return Err(mismatch("mask", "a first visible row that fits into `i32`"));
                    }
                }

                point[Affine::ELEMENT] = 0;
            }
        }
    }

    Ok(())
}

/// Extracts the probability from the values of the score, the normalizer and the mask, and covers it. Hidden keys must
/// have a probability of zero, both for the mask of the definition and for the infinite scores of the schedule.
fn probability_formula(
    flow: &mut Dataflow,
    [score, normalizer, mask]: [ValueId; 3],
    probability: ValueId,
) -> Result<Elementwise> {
    let formula = |score_source, visible| {
        let sources = [
            (score, score_source),
            (normalizer, ElementwiseSource::Input),
            (mask, ElementwiseSource::Condition(visible)),
        ];

        flow.formula(&sources, probability, ElementwiseArithmetic::default().with_base_two().with_fused_sums())
    };

    let visible = formula(ElementwiseSource::Input, true)?;
    let hidden = formula(ElementwiseSource::Input, false)?;
    let excluded = formula(ElementwiseSource::Number(f32::NEG_INFINITY), true)?;
    if [&hidden, &excluded].map(Elementwise::constant) != [Some(0.0); 2] {
        return Err(mismatch("probability", "zero for hidden keys"));
    }

    if [visible.axes(0), visible.axes(1)] != [MATRIX_AXES, ROW_AXES] {
        return Err(mismatch("probability", "the score of its row and column and the normalizer of its query row"));
    }

    cover(flow, &[&visible, &hidden]);
    Ok(visible)
}

/// Extracts the cotangent of the scores from the values of the probability, the cotangent of the probability and the
/// row sum, and covers it.
fn score_cotangent_formula(flow: &mut Dataflow, sources: [ValueId; 3], cotangent: ValueId) -> Result<Elementwise> {
    let sources = sources.map(|source| (source, ElementwiseSource::Input));
    let formula = flow.formula(&sources, cotangent, ElementwiseArithmetic::default())?;
    if [formula.axes(0), formula.axes(1), formula.axes(2)] != [MATRIX_AXES, MATRIX_AXES, ROW_AXES] {
        return Err(mismatch("score cotangent", "matrices of the same row and column and the sum of the query row"));
    }

    cover(flow, &[&formula]);
    Ok(formula)
}

#[cfg(test)]
mod tests {
    use ryft::cuda::kernels::ptx::Target;
    use ryft::{ArrayType, kernel};

    use super::super::{describe, matrix};
    use super::*;

    /// Backward definition for two interleaved query heads. It is correct if all three constants are zero. Any other
    /// `DEFECT` selects one change that the schedule does not implement, or that has to change its formulas.
    /// The windows of the first two accumulators move down by `QUERY_ROWS` or `KEY_ROWS` for the second subgroup,
    /// which moves all tiles in them.
    #[kernel(grid(group = keys.shape()[1] / 128, subgroup = 2, tile = keys.shape()[0] / 256))]
    fn altered_backward<const DEFECT: usize, const QUERY_ROWS: usize, const KEY_ROWS: usize>(
        #[input(data_type = BF16, rank = 2)] queries: &Array,
        #[input(data_type = BF16, rank = 2, block = [256, 128], index = [tile, group])] keys: &Array,
        #[input(data_type = BF16, rank = 2, block = [256, 128], index = [tile, group])] values: &Array,
        #[input(data_type = F32, rank = 2)] normalizers: &Array,
        #[input(data_type = BF16, rank = 2)] cotangents: &Array,
        #[input(data_type = F32, rank = 2)] total_cotangents: &Array,
        #[inout(
            data_type = F32,
            rank = 2,
            block = [queries.shape()[0] * queries.shape()[1] / 128, 128],
            start = [subgroup * QUERY_ROWS, 0],
            boundary = masked,
        )]
        query_cotangents: &mut Array,
        #[inout(
            data_type = F32,
            rank = 2,
            block = [keys.shape()[0] * keys.shape()[1] / 128, 128],
            start = [subgroup * KEY_ROWS, 0],
            boundary = masked,
        )]
        key_cotangents: &mut Array,
        #[inout(data_type = F32, rank = 2)] value_cotangents: &mut Array,
    ) {
        let key = keys.load();
        let value = values.load();
        let query_tiles = queries.tiles([64, 256]).pad(0.0);
        let cotangent_tiles = cotangents.tiles([64, 256]).pad(0.0);
        let normalizer_tiles = normalizers.tiles([1, 128]).pad(0.0);
        let total_cotangent_tiles = total_cotangents.tiles([1, 128]).pad(0.0);
        let query_updates = query_cotangents.tiles([128, 128]);
        let key_updates = key_cotangents.tiles([256, 128]);
        let value_updates = value_cotangents.tiles([256, 128]);

        let key_tile = tile as u32;
        let row_head = (group as u32) * 2u32 + (subgroup as u32);
        let tiles = scalar::<u32>(queries.shape()[0] / 64);
        let count = tiles - key_tile * 4u32;
        #[specialize]
        let first_tile = if DEFECT == 1 { key_tile * 4u32 + 1u32 } else { key_tile * 4u32 };

        #[specialize]
        let mut key_sum = if DEFECT == 2 { full::<f32>([256, 128], 1.0) } else { zeros::<f32>([256, 128]) };
        let mut value_sum = zeros::<f32>([256, 128]);
        let mut visit = 0u32;
        #[bound(queries.shape()[0] / 64)]
        while visit < count {
            let query_tile = first_tile + visit;
            let query = query_tiles.load([query_tile, row_head]).reshape([128, 128]);
            let cotangent = cotangent_tiles.load([query_tile, row_head]).reshape([128, 128]);
            let statistics = normalizer_tiles.load([row_head, query_tile]);
            let sums = total_cotangent_tiles.load([row_head, query_tile]);
            #[specialize]
            let normalizer = if DEFECT == 3 { sums } else { statistics };
            #[specialize]
            let total_cotangent = if DEFECT == 3 { statistics } else { sums };

            #[specialize]
            let key_rows = if DEFECT == 15 {
                (((iota::<u32>(256) + key_tile * 256u32) as u8) as u32) * 2u32
            } else if DEFECT == 16 {
                (iota::<u32>(1) + key_tile * 256u32) * 2u32
            } else if DEFECT == 19 {
                (iota::<u32>(256) + key_tile * 1073741824u32) * 2u32
            } else {
                (iota::<u32>(256) + key_tile * 256u32) * 2u32
            };
            #[specialize]
            let query_rows = if DEFECT == 17 {
                iota::<u32>(1) + query_tile * 128u32
            } else {
                iota::<u32>(128) + query_tile * 128u32
            };
            let rows = key_rows.broadcast([256, 128], [0]);
            let columns = query_rows.broadcast([256, 128], [1]);
            #[specialize]
            let mask = if DEFECT == 4 {
                rows < columns
            } else if DEFECT == 5 {
                rows >= columns
            } else if DEFECT == 18 {
                (key_rows as bf16).broadcast([256, 128], [0]) <= (query_rows as bf16).broadcast([256, 128], [1])
            } else {
                rows <= columns
            };

            let product = key.dot::<f32>(query, contracting = ([1], [1]));
            let hidden = 1.0f32 / 0.0f32;
            let probability = (product - select(mask, normalizer * 0.6931472f32, hidden)).exp();
            let rounded = probability as bf16;
            #[specialize]
            let probability_cotangent = if DEFECT == 6 {
                key.dot::<f32>(cotangent, contracting = ([1], [1]))
            } else {
                value.dot::<f32>(cotangent, contracting = ([1], [1]))
            };
            #[specialize]
            let score_cotangent = if DEFECT == 7 {
                (probability * (probability_cotangent - total_cotangent)) as bf16
            } else if DEFECT == 8 {
                ((rounded as f32) * (probability_cotangent + total_cotangent)) as bf16
            } else {
                (probability * (probability_cotangent + total_cotangent)) as bf16
            };

            #[specialize]
            if DEFECT == 9 {
                key_sum += score_cotangent.dot::<f32>(query);
            } else if DEFECT == 10 {
                key_sum += score_cotangent.dot::<f32>(query);
                value_sum += rounded.dot::<f32>(cotangent);
                value_sum += rounded.dot::<f32>(cotangent);
            } else {
                key_sum += score_cotangent.dot::<f32>(query);
                value_sum += rounded.dot::<f32>(cotangent);
            }

            #[specialize]
            let query_cotangent = if DEFECT == 20 {
                key.dot::<f32>(score_cotangent, contracting = ([0], [0])).transpose([1, 0])
            } else {
                score_cotangent.dot::<f32>(key, contracting = ([0], [0]))
            };
            #[specialize]
            let stripes = if DEFECT == 11 {
                query_cotangent.reshape([128, 32, 4]).transpose([1, 0, 2]).reshape([128, 128])
            } else {
                query_cotangent.reshape([2, 64, 2, 16, 4]).transpose([0, 3, 2, 1, 4]).reshape([128, 128])
            };
            #[specialize]
            if DEFECT == 12 {
                query_updates.reduce_sum([(3u32 - row_head) * tiles + query_tile, 0u32], stripes);
            } else if DEFECT == 13 {
                query_updates.store([row_head * tiles + query_tile, 0u32], stripes);
            } else {
                query_updates.reduce_sum([row_head * tiles + query_tile, 0u32], stripes);
            }
            visit += 1u32;
        }

        let offset = (group as u32) * scalar::<u32>(keys.shape()[0] / 256) + key_tile;
        #[specialize]
        let key_total = if DEFECT == 14 { key_sum * 2.0f32 } else { key_sum };
        let key_stripes = key_total.reshape([2, 128, 32, 4]).transpose([0, 2, 1, 3]).reshape([256, 128]);
        key_updates.reduce_sum([offset, 0u32], key_stripes);
        let value_stripes = value_sum.reshape([2, 128, 32, 4]).transpose([0, 2, 1, 3]).reshape([256, 128]);
        value_updates.reduce_sum([offset, 0u32], value_stripes);
    }

    /// Matches [`altered_backward`] with unchanged windows against the schedule.
    fn bind<const DEFECT: usize>() -> std::result::Result<BackwardBindings, (String, String)> {
        bind_windows::<DEFECT, 0, 0>()
    }

    /// Matches [`altered_backward`] against the schedule. An error of the verifier has the subject `verify`.
    fn bind_windows<const DEFECT: usize, const QUERY_ROWS: usize, const KEY_ROWS: usize>()
    -> std::result::Result<BackwardBindings, (String, String)> {
        let workload = Workload::new(512, 8, 2, 128).unwrap();
        let types = BACKWARD_PARAMETERS.map(|array| {
            let is_half = matches!(array, Array::Query | Array::Key | Array::Value | Array::OutputCotangent);
            ArrayType::new_static(if is_half { DataType::BF16 } else { DataType::F32 }, matrix(&workload, array))
        });
        let [q, k, v, n, d, s, dq, dk, dv] = &types;
        let definition = altered_backward::definition::<DEFECT, QUERY_ROWS, KEY_ROWS>(q, k, v, n, d, s, dq, dk, dv);
        let definition = definition.unwrap();
        let kernel = definition.verify().map_err(|error| ("verify".to_string(), error.to_string()))?;
        BackwardBindings::new(kernel, &workload).map_err(describe)
    }

    #[test]
    fn test_backward_bindings_new() {
        let expected = bind::<0>().unwrap();
        for (name, result, operation, capability) in [
            ("first tile skipped", bind::<1>(), "window", "the rows of the visit in QueryAccumulator"),
            ("keys start at one", bind::<2>(), "while", "sums that start at zero"),
            ("statistics swapped", bind::<3>(), "tile_load", "blocks of 1 by 128 in RowNormalizer"),
            ("mask reversed", bind::<5>(), "compare", "keys that are visible from some query row on"),
            ("keys as values", bind::<6>(), "reference_read", "the matrix Value"),
            ("probability rounded", bind::<8>(), "convert_element_type", "a conversion that does not round"),
            ("values missing", bind::<9>(), "zero", "a matrix product of the visit"),
            ("values added twice", bind::<10>(), "while", "sums that grow once per visit"),
            (
                "stripes not interleaved",
                bind::<11>(),
                "tile_store",
                "a product with channels in its columns, in the order of the tile",
            ),
            (
                "product transposed",
                bind::<20>(),
                "tile_store",
                "a product with channels in its columns, in the order of the tile",
            ),
            ("row heads reversed", bind::<12>(), "window", "the rows of the visit in QueryAccumulator"),
            ("queries stored", bind::<13>(), "verify", "kernel parameter 6 has overlapping mutable windows"),
            ("keys doubled", bind::<14>(), "mul", "a matrix product of the visit"),
            ("key rows wrap in `u8`", bind::<15>(), "window", "complete tiles and indices that do not wrap around"),
            ("mask of one key", bind::<16>(), "broadcast", "one `U32` element for each of 256 positions"),
            ("mask of one row", bind::<17>(), "broadcast", "one `U32` element for each of 128 positions"),
            ("mask in `bf16`", bind::<18>(), "broadcast", "one `U32` element for each of 256 positions"),
            ("boundary beyond `i32`", bind::<19>(), "mask", "a first visible row that fits into `i32`"),
            ("query window moved", bind_windows::<0, 128, 0>(), "window", "the whole array QueryAccumulator"),
            ("key window moved", bind_windows::<0, 0, 256>(), "window", "the whole array KeyAccumulator"),
        ] {
            assert_eq!(result, Err((operation.to_string(), capability.to_string())), "{name}");
        }

        // These two only change a formula, so the kernel has to change with them.
        assert_eq!(
            bind::<4>().unwrap(),
            BackwardBindings { mask: expected.mask.map(|mask| Mask { offset: 1, ..mask }), ..expected.clone() }
        );
        let changed = bind::<7>().unwrap();
        assert_ne!(changed.score_cotangent, expected.score_cotangent);
        assert_eq!(BackwardBindings { score_cotangent: expected.score_cotangent.clone(), ..changed }, expected);
    }

    // Changed formulas have to reach the instructions.
    #[test]
    fn test_backward_bindings_schedule() {
        let workload = Workload::new(512, 8, 2, 128).unwrap();
        let instructions = [bind::<0>(), bind::<4>(), bind::<7>()].map(|bindings| {
            let program = backward::schedule(&workload, &bindings.unwrap()).unwrap();
            program.verify(Target::Sm100a).unwrap().emit(None).unwrap().text().to_string()
        });
        let [correct, exclusive, subtracted] = &instructions;
        assert_eq!(correct.matches("add.rn.f32x2").count(), subtracted.matches("sub.rn.f32x2").count());
        assert_eq!(subtracted.matches("add.rn.f32x2").count(), 0);
        assert_ne!(correct, exclusive);
    }
}
