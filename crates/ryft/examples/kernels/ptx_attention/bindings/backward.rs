//! Bindings of the backward pass.

use ryft::cuda::kernels::ptx::{Elementwise, ElementwiseArithmetic, ElementwiseSource, Pair, Value};
use ryft::kernels::{KernelOperation, KernelParameterAccess, VerifiedKernel};
use ryft::{ArrayOperation, ComparisonDirection, DataType, InstructionId, ValueId};

use super::super::backward::{self, BackwardFormulas, Dimension, Operand, Product, ScorePosition};
use super::super::backward_registers;
use super::super::dataflow::{Affine, Dataflow, Result, mismatch, one};
use super::super::definitions::{BACKWARD_PARAMETERS, DIRECT_BACKWARD_PARAMETERS};
use super::super::postprocess::TileOrder;
use super::super::workload::{self, Array, CHANNELS, HEADS_PER_GROUP, ProductMemory, TILE_ROWS, TILE_VALUES, Workload};
use super::{
    MATRIX_AXES, Window, bind_length, compared, comparison, cover, in_front_of_length, is_product, matrix_windows,
    sampled_visits, validate_product, validate_signature, validate_window, written,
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
    /// Matches a definition against the schedule of a workload. Its parameters are [`BACKWARD_PARAMETERS`] for products
    /// in tensor memory and [`DIRECT_BACKWARD_PARAMETERS`] for products in registers.
    ///
    /// For [`workload::Mask::Lengths`], the schedule omits each cluster without tokens. All of its keys are hidden, so
    /// the definition only adds products with a probability of zero there.
    ///
    /// # Errors
    ///
    /// Returns an error that names the first part of the definition that the schedule does not implement.
    pub(crate) fn new(kernel: VerifiedKernel<'_>, workload: &Workload) -> Result<Self> {
        let mut flow = Dataflow::new(kernel)?;
        let parameters = parameters(workload);
        let clusters = workload.tokens() / workload.tiles().backward_keys();
        let grid = match workload.product_memory() {
            ProductMemory::TensorMemory => {
                vec![workload.key_value_heads(), HEADS_PER_GROUP / workload.pack_factor(), clusters]
            }
            ProductMemory::Registers => vec![workload.key_value_heads(), clusters],
        };

        bind_length(&mut flow, workload)?;
        validate_signature(&flow, workload, &grid, parameters, 6, |array| match array {
            Array::KeyCotangent | Array::ValueCotangent => KernelParameterAccess::WriteOnly,
            _ => KernelParameterAccess::ReadWrite,
        })?;

        let (updates, mut windows) = updates(&mut flow, workload)?;
        let (products, operands) = products(&mut flow, workload, updates)?;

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
        let (keys, rows) = (workload.tiles().backward_keys(), workload.tiles().backward_rows());
        let boundary = match workload.mask() {
            workload::Mask::Causal => Boundary::Row(Mask::new(&mut flow, comparison, workload)?),
            workload::Mask::Lengths { .. } => {
                Boundary::Length(in_front_of_length(&mut flow, comparison, &[0], [keys, rows])?)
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

        windows.push(Window::new(&mut flow, normalizer, [1, rows], Array::RowNormalizer, parameters)?);
        windows.push(Window::new(&mut flow, row_sum, [1, rows], Array::RowSum, parameters)?);

        // Row `r` of a packed block already is token `r / pack_factor` of query head `r % pack_factor`.
        let packed = Some([rows / workload.pack_factor(), CHANNELS * workload.pack_factor()]);
        let matrices = [
            (Array::Query, operands[Operand::Query as usize], packed),
            (Array::OutputCotangent, operands[Operand::OutputCotangent as usize], packed),
            (Array::Key, operands[Operand::Key as usize], None),
            (Array::Value, operands[Operand::Value as usize], None),
        ];

        windows.extend(matrix_windows(&mut flow, parameters, &matrices)?);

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

/// Returns the parameters of the definition that a workload needs.
fn parameters(workload: &Workload) -> &'static [Array] {
    match workload.product_memory() {
        ProductMemory::TensorMemory => &BACKWARD_PARAMETERS,
        ProductMemory::Registers => &DIRECT_BACKWARD_PARAMETERS,
    }
}

/// Returns the tile of query rows of a visit in the schedule of a workload. It is a linear function.
fn query_tile(workload: &Workload, cluster: u32, visit: u32) -> u32 {
    match workload.product_memory() {
        ProductMemory::TensorMemory => backward::query_tile(workload, cluster, visit),
        ProductMemory::Registers => backward_registers::query_tile(workload, visit),
    }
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
        let shape = [workload.tiles().backward_keys(), workload.tiles().backward_rows()];
        let (keys, queries) = (compared(flow, id, 0, &[0], shape)?, compared(flow, id, 1, &[1], shape)?);

        // The definition counts visits, and the schedule knows the query tile of each one. The cluster is the last
        // coordinate of the grid.
        let boundary = Affine::constant(offset) + keys - queries.without(Affine::ELEMENT);
        let cluster = flow.grid().len() - 1;
        let [start, next_cluster, next_visit] =
            [(0, 0), (1, 0), (0, 1)].map(|(cluster, visit)| i64::from(query_tile(workload, cluster, visit)));
        let query_tile = -boundary.coefficient(Affine::VISIT) * (next_visit - start);
        let this = Self {
            key_tile: boundary.coefficient(cluster) + query_tile * (next_cluster - start),
            key_row: boundary.coefficient(Affine::ELEMENT),
            query_tile,
            offset: boundary.at(&[0; Affine::VARIABLES]) + query_tile * start,
        };

        let rows = [this.key_tile, this.key_row, this.query_tile];
        if queries.coefficient(Affine::ELEMENT) != 1
            || (0..cluster).any(|head| boundary.coefficient(head) != 0)
            || rows.iter().any(|rows| *rows <= 0)
            || this.key_tile % this.key_row != 0
        {
            return Err(flow.unsupported(id, "a boundary that only depends on the key and the query row"));
        }
        Ok((this, boundary))
    }

    /// Returns the first visible row.
    fn at(&self, key_tile: u32, key_row: u32, query_tile: u32) -> i64 {
        let [key_tile, key_row, query_tile] = [key_tile, key_row, query_tile].map(i64::from);
        key_tile * self.key_tile + key_row * self.key_row - query_tile * self.query_tile + self.offset
    }
}

/// Follows the three results of a backward definition from their stores to the products. Returns the products for the
/// cotangents of the queries, keys and values, and the windows of the accumulators.
fn updates(flow: &mut Dataflow, workload: &Workload) -> Result<([InstructionId; 3], Vec<Window>)> {
    let is_update =
        |operation: &KernelOperation| matches!(operation, KernelOperation::TileStore(store) if store.is_reduction());

    // The query cotangent leaves the loop in every visit. The other two leave it after the last one.
    let query_store = one(flow.instructions(flow.body(), is_update), "store of the query cotangent")?;
    if workload.product_memory() == ProductMemory::Registers {
        return direct_updates(flow, workload, query_store);
    }

    let stores = flow.instructions(flow.entry(), is_update);
    let [first_store, second_store] = stores[..] else {
        return Err(mismatch("entry region", "one store for each of the key and value cotangents"));
    };

    let query = accumulated_product(flow, workload, query_store, Array::QueryAccumulator)?;
    let first = accumulated_product(flow, workload, first_store, Array::KeyAccumulator)?;
    let second = accumulated_product(flow, workload, second_store, Array::ValueAccumulator)?;

    // The query and the key cotangent multiply the same score cotangents.
    let first_is_key = flow.input(first, 0) == flow.input(query, 0);
    let ((key, key_store), (value, value_store)) = if first_is_key {
        ((first, first_store), (second, second_store))
    } else {
        ((second, second_store), (first, first_store))
    };

    let (keys, rows) = (workload.tiles().backward_keys(), workload.tiles().backward_rows());
    let windows = vec![
        Window::new(flow, query_store, [rows, CHANNELS], Array::QueryAccumulator, &BACKWARD_PARAMETERS)?,
        Window::new(flow, key_store, [keys, CHANNELS], Array::KeyAccumulator, &BACKWARD_PARAMETERS)?,
        Window::new(flow, value_store, [keys, CHANNELS], Array::ValueAccumulator, &BACKWARD_PARAMETERS)?,
    ];

    Ok(([query, key, value], windows))
}

/// Like [`updates`] for a block that owns all contributions to its keys and values. It rounds their sums and stores
/// them to the complete windows of two outputs. The verifier has shown that these windows do not overlap, so every key
/// has one owner.
fn direct_updates(
    flow: &mut Dataflow,
    workload: &Workload,
    query_store: InstructionId,
) -> Result<([InstructionId; 3], Vec<Window>)> {
    let query = accumulated_product(flow, workload, query_store, Array::QueryAccumulator)?;
    let mut direct = |array: Array| {
        let (value, order) = written(flow, &DIRECT_BACKWARD_PARAMETERS, array)?;
        if !order.is_sorted() {
            return Err(mismatch("cotangent", format!("the rows and channels of {array:?} in their order")));
        }

        let sums = flow.rounded(value)?;
        let carry = flow.carry(sums);
        let carry = carry.ok_or_else(|| mismatch("cotangent", format!("the sums of all visits for {array:?}")))?;
        let value = flow.accumulated(carry)?;
        visit_product(flow, value)
    };

    let (key, value) = (direct(Array::KeyCotangent)?, direct(Array::ValueCotangent)?);
    let block = [workload.tiles().backward_rows(), CHANNELS];
    let window = Window::new(flow, query_store, block, Array::QueryAccumulator, &DIRECT_BACKWARD_PARAMETERS)?;
    Ok(([query, key, value], vec![window]))
}

/// Follows the update of an accumulator from its store to the product of a visit. The values have to be in the order
/// of the tiles of the accumulator.
fn accumulated_product(
    flow: &mut Dataflow,
    workload: &Workload,
    store: InstructionId,
    accumulator: Array,
) -> Result<InstructionId> {
    let (value, positions) = flow.arrangement(flow.input(store, 3))?;
    validate_order(&positions, TileOrder::new(workload, accumulator))
        .ok_or_else(|| flow.unsupported(store, "a product with channels in its columns, in the order of the tile"))?;

    let value = match flow.carry(value) {
        Some(carry) => flow.accumulated(carry)?,
        None => value,
    };

    let product = flow.producer(value).ok_or_else(|| flow.unsupported(store, "a matrix product"))?;
    visit_product(flow, value).map_err(|_| flow.unsupported(product, "a matrix product of the visit"))
}

/// Returns the product of a visit that computes a value.
fn visit_product(flow: &Dataflow, value: ValueId) -> Result<InstructionId> {
    let product = flow.producer(value).ok_or_else(|| mismatch("cotangent", "a matrix product"))?;
    if product.region() != flow.body() || !is_product(flow, product) {
        return Err(flow.unsupported(product, "a matrix product of the visit"));
    }

    Ok(product)
}

/// Assigns the products of a visit to the ones of the schedule, starting from the result of [`updates`]. Returns the
/// products in the order of [`Product::ALL`] and their matrices in the order of [`Operand`].
fn products(
    flow: &mut Dataflow,
    workload: &Workload,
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
        let shapes = [left, right].map(|operand| {
            operand.dimensions().map(|dimension| match dimension {
                Dimension::Channels => CHANNELS,
                Dimension::Keys => workload.tiles().backward_keys(),
                Dimension::Queries => workload.tiles().backward_rows(),
            })
        });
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
    let (keys, rows) = (workload.tiles().backward_keys(), workload.tiles().backward_rows());
    for cluster in 0..workload.tokens() / keys {
        for row_head in 0..workload.row_heads() {
            let mut point = [0; Affine::VARIABLES];
            let coordinates = match workload.product_memory() {
                ProductMemory::TensorMemory => &[row_head / subgroups, row_head % subgroups, cluster][..],
                ProductMemory::Registers => &[row_head, cluster],
            };

            for (variable, coordinate) in point.iter_mut().zip(coordinates) {
                *variable = index(*coordinate);
            }

            let start = [cluster * keys, backward::key_value_head(workload, row_head) * CHANNELS];
            for (parameter, array) in parameters(workload).iter().enumerate() {
                let is_owned = matches!(array, Array::Key | Array::Value | Array::KeyCotangent | Array::ValueCotangent);
                let tile = is_owned.then_some((start, [keys, CHANNELS]));
                validate_window(flow, workload, parameter, *array, &point[..coordinates.len()], tile)?;
            }

            // Each block of a cluster adds to its own tile, so both tiles have to be neighbors.
            let tiles = [0, 1].map(|rank| backward::key_accumulator_tile(workload, cluster, row_head, rank));
            if workload.product_memory() == ProductMemory::TensorMemory && tiles[1] != tiles[0] + 1 {
                return Err(mismatch("window", "neighboring tiles of a cluster"));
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

                let query_tile = query_tile(workload, cluster, visit);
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
                            backward::query_accumulator_tile(workload, row_head, query_tile) * rows * CHANNELS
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

                // The schedule only evaluates the mask in the visits to the tokens of the keys, which are the first or
                // the last ones. The boundary is linear in the key.
                let masked_visits = backward::masked_visits(workload);
                let is_masked = match workload.product_memory() {
                    ProductMemory::TensorMemory => visit < masked_visits,
                    ProductMemory::Registers => visit + masked_visits >= count,
                };

                for key_row in [0, keys - 1] {
                    point[Affine::ELEMENT] = index(key_row);
                    let first = boundary.at(&point);
                    let visible = is_masked || first <= 0;
                    if first != mask.at(cluster, key_row, query_tile) || !visible {
                        return Err(mismatch("mask", "visible keys in the other visits"));
                    }

                    // The schedule also subtracts the position of a row in the tile.
                    if first.abs() > i64::from(i32::MAX) - index(rows) {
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
        return Err(mismatch("probability", "zero for hidden keys, with a factor of the score up to one"));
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
    use ryft::{
        ArrayIrType, ArrayIrValue, ArrayType, CapturePlacementContext, NamedAxes, ProgramError, StagingContext, Typed,
        ValueProjection, kernel,
    };

    use super::super::super::definitions::{self, Derivation, Tile};
    use super::super::{describe, matrix};
    use super::*;

    /// Probabilities of scaled scores and their sum for each query row.
    #[kernel]
    fn scaled_probabilities(
        #[input(data_type = F32, rank = 2)] scores: &Array,
        #[input(data_type = F32, rank = 2)] normalizers: &Array,
        #[output(data_type = F32, shape = [scores.shape()[0], scores.shape()[1]])] probability: &mut Array,
        #[output(data_type = F32, shape = [1, scores.shape()[1]])] mass: &mut Array,
    ) {
        let weight = (scores.load() * 0.125f32 - normalizers.load()).exp();
        probability.store(weight);
        mass.store(weight.sum_keep_dims([0]));
    }

    /// Inlines the pullback of [`scaled_probabilities`] and returns the cotangent of the scores.
    fn scaled_score_cotangent<C>(
        scores: &Tile<C>,
        normalizers: &Tile<C>,
        probability: &Tile<C>,
        probability_cotangent: &Tile<C>,
        mass_cotangent: &Tile<C>,
    ) -> std::result::Result<Tile<C>, ProgramError>
    where
        C: StagingContext<Type = ArrayIrType, Constant = ArrayIrValue<ryft::Array>, Operation = KernelOperation>
            + NamedAxes
            + CapturePlacementContext,
    {
        let definition = scaled_probabilities::definition(&scores.r#type(), &normalizers.r#type());
        let definition = definition.map_err(ProgramError::custom)?;
        let verified = definition.verify().map_err(ProgramError::custom)?;
        let pullback = verified.pullback_with_saved_outputs(&[0], &[0, 1], &[0]).map_err(ProgramError::custom)?;
        let inputs = [scores, normalizers, probability, probability_cotangent, mass_cotangent];
        let inputs = inputs.map(|tile| tile.value().clone());
        let outputs = pullback.inline_for_accumulation(scores.value().context(), &inputs)?;
        Ok(outputs.into_iter().next().unwrap().into_projected()?)
    }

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
            let offset = select(mask, normalizer * 0.6931472f32, hidden);
            #[specialize]
            let probability = if DEFECT >= 21 { (product * 0.125f32 - offset).exp() } else { (product - offset).exp() };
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
            } else if DEFECT == 21 {
                (0.125f32 * (probability * (probability_cotangent + total_cotangent))) as bf16
            } else if DEFECT == 22 {
                scaled_score_cotangent(product, offset, probability, probability_cotangent, total_cotangent) as bf16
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

    /// Like [`altered_backward`] for a block that owns all contributions to its keys and values. `MOVED` moves the
    /// window of the key cotangents by a number of tiles.
    #[kernel(grid(group = keys.shape()[1] / 128, tile = keys.shape()[0] / 64))]
    fn altered_direct<const DEFECT: usize, const MOVED: usize>(
        #[input(data_type = BF16, rank = 2)] queries: &Array,
        #[input(data_type = BF16, rank = 2, block = [64, 128], index = [tile, group])] keys: &Array,
        #[input(data_type = BF16, rank = 2, block = [64, 128], index = [tile, group])] values: &Array,
        #[input(data_type = F32, rank = 2)] normalizers: &Array,
        #[input(data_type = BF16, rank = 2)] cotangents: &Array,
        #[input(data_type = F32, rank = 2)] total_cotangents: &Array,
        #[inout(data_type = F32, rank = 2)] query_cotangents: &mut Array,
        #[output(
            data_type = BF16,
            shape = [keys.shape()[0], keys.shape()[1]],
            block = [64, 128],
            index = [(tile + MOVED) % 8, group],
        )]
        key_cotangents: &mut Array,
        #[output(
            data_type = BF16,
            shape = [keys.shape()[0], keys.shape()[1]],
            block = [64, 128],
            index = [tile, group],
        )]
        value_cotangents: &mut Array,
    ) {
        let key = keys.load();
        let value = values.load();
        let query_tiles = queries.tiles([16, 512]).pad(0.0);
        let cotangent_tiles = cotangents.tiles([16, 512]).pad(0.0);
        let normalizer_tiles = normalizers.tiles([1, 64]).pad(0.0);
        let total_cotangent_tiles = total_cotangents.tiles([1, 64]).pad(0.0);
        let query_updates = query_cotangents.tiles([64, 128]);

        // A key tile only contributes to query rows from its first token on.
        let key_tile = tile as u32;
        let tiles = scalar::<u32>(queries.shape()[0] / 16);
        let count = tiles - key_tile * 4u32;

        #[specialize]
        let mut key_sum = if DEFECT == 1 { full::<f32>([64, 128], 1.0) } else { zeros::<f32>([64, 128]) };
        let mut value_sum = zeros::<f32>([64, 128]);
        let mut visit = 0u32;
        #[bound(queries.shape()[0] / 16)]
        while visit < count {
            #[specialize]
            let query_tile = if DEFECT == 2 { key_tile * 4u32 + visit } else { tiles - 1u32 - visit };
            let query = query_tiles.load([query_tile, group]).reshape([64, 128]);
            let normalizer = normalizer_tiles.load([group, query_tile]) * 0.6931472f32;
            let cotangent = cotangent_tiles.load([query_tile, group]).reshape([64, 128]);
            let total_cotangent = total_cotangent_tiles.load([group, query_tile]);

            // The first of the four interleaved rows of a key token is visible to all rows from there on.
            let rows = (iota::<u32>(64) + key_tile * 64u32) * 4u32;
            let columns = iota::<u32>(64) + query_tile * 64u32;
            let key_rows = rows.broadcast([64, 64], [0]);
            let query_rows = columns.broadcast([64, 64], [1]);
            #[specialize]
            let mask = if DEFECT == 3 { key_rows < query_rows } else { key_rows <= query_rows };

            let hidden = 1.0f32 / 0.0f32;
            let product = key.dot::<f32>(query, contracting = ([1], [1]));
            let probability = (product - select(mask, normalizer, hidden)).exp();
            let probability_cotangent = value.dot::<f32>(cotangent, contracting = ([1], [1]));
            let score_cotangent = (probability * (probability_cotangent + total_cotangent)) as bf16;
            let value_update = (probability as bf16).dot::<f32>(cotangent);
            #[specialize]
            if DEFECT == 4 {
                value_sum = value_update;
            } else {
                value_sum += value_update;
            }
            key_sum += score_cotangent.dot::<f32>(query);
            let query_cotangent = score_cotangent.dot::<f32>(key, contracting = ([0], [0]));

            #[specialize]
            let fragments = if DEFECT == 5 {
                query_cotangent.reshape([64, 2, 16, 4]).transpose([2, 1, 0, 3]).reshape([64, 128])
            } else {
                let digits = query_cotangent.reshape([4, 2, 8, 2, 8, 4, 2]);
                digits.transpose([4, 1, 6, 3, 0, 2, 5]).reshape([64, 128])
            };
            query_updates.reduce_sum([(group as u32) * tiles + query_tile, 0u32], fragments);
            visit += 1u32;
        }

        #[specialize]
        if DEFECT == 6 {
            key_cotangents.store((key_sum * 2.0f32) as bf16);
            value_cotangents.store(value_sum as bf16);
        } else if DEFECT == 7 {
            key_cotangents.store(value_sum as bf16);
            value_cotangents.store(key_sum as bf16);
        } else if DEFECT == 8 {
            key_cotangents.store(key_sum.reshape([2, 32, 128]).transpose([1, 0, 2]).reshape([64, 128]) as bf16);
            value_cotangents.store(value_sum as bf16);
        } else {
            key_cotangents.store(key_sum as bf16);
            value_cotangents.store(value_sum as bf16);
        }
    }

    /// Matches [`altered_direct`] against the schedule for products in registers.
    fn bind_direct<const DEFECT: usize, const MOVED: usize>() -> std::result::Result<BackwardBindings, (String, String)>
    {
        let workload = Workload::for_target(Target::Sm121, 512, 8, 2, 128).unwrap();
        let types = DIRECT_BACKWARD_PARAMETERS.map(|array| {
            let is_float = matches!(array, Array::RowNormalizer | Array::RowSum | Array::QueryAccumulator);
            ArrayType::new_static(if is_float { DataType::F32 } else { DataType::BF16 }, matrix(&workload, array))
        });
        let [q, k, v, n, d, s, dq, _, _] = &types;
        let definition = altered_direct::definition::<DEFECT, MOVED>(q, k, v, n, d, s, dq).unwrap();
        BackwardBindings::new(definition.verify().unwrap(), &workload).map_err(describe)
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

        // A scale of the scores changes both formulas. Its derived cotangent is the written one.
        let scaled = bind::<21>().unwrap();
        assert_ne!(scaled.probability, expected.probability);
        assert_ne!(scaled.score_cotangent, expected.score_cotangent);
        assert_eq!(bind::<22>().unwrap(), scaled);
    }

    #[test]
    fn test_backward_bindings_new_direct() {
        // Both sources of the cotangents have to give the same formulas for every shape.
        for (tokens, heads) in [(64, 1), (192, 2), (512, 8), (2048, 8), (8192, 8), (32768, 8)] {
            let workload = Workload::for_target(Target::Sm121, tokens, 4 * heads, heads, 128).unwrap();
            let [explicit, derived] = [Derivation::Explicit, Derivation::Derived].map(|derivation| {
                let definition = definitions::backward(&workload, derivation).unwrap();
                BackwardBindings::new(definition.verify().unwrap(), &workload).map_err(describe).unwrap()
            });
            assert_eq!(explicit, derived, "{tokens} tokens");
        }

        let expected = bind_direct::<0, 0>().unwrap();
        for (name, result, operation, capability) in [
            ("keys start at one", bind_direct::<1, 0>(), "while", "sums that start at zero"),
            (
                "visits upward",
                bind_direct::<2, 0>(),
                "compare",
                "a boundary that only depends on the key and the query row",
            ),
            ("values of the last visit", bind_direct::<4, 0>(), "while", "sums that grow once per visit"),
            (
                "order of B200",
                bind_direct::<5, 0>(),
                "tile_store",
                "a product with channels in its columns, in the order of the tile",
            ),
            ("keys doubled", bind_direct::<6, 0>(), "cotangent", "the sums of all visits for KeyCotangent"),
            ("keys and values swapped", bind_direct::<7, 0>(), "product of the keys and queries", "a match"),
            ("key rows permuted", bind_direct::<8, 0>(), "cotangent", "the sums of all visits for KeyCotangent"),
            ("key window moved", bind_direct::<0, 1>(), "window", "the rows of the tile in KeyCotangent"),
        ] {
            assert_eq!(result, Err((operation.to_string(), capability.to_string())), "{name}");
        }

        // The comparison only changes a formula, so the kernel has to change with it.
        let mask = expected.mask.map(|mask| Mask { offset: 1, ..mask });
        assert_eq!(bind_direct::<3, 0>().unwrap(), BackwardBindings { mask, ..expected });
    }

    // Changed formulas have to reach the instructions.
    #[test]
    fn test_backward_bindings_schedule() {
        let workload = Workload::new(512, 8, 2, 128).unwrap();
        let instructions = [bind::<0>(), bind::<4>(), bind::<7>(), bind::<22>()].map(|bindings| {
            let program = backward::schedule(&workload, &bindings.unwrap()).unwrap();
            program.verify(Target::Sm100a).unwrap().emit(None).unwrap().text().to_string()
        });
        let [correct, exclusive, subtracted, scaled] = &instructions;
        assert_eq!(correct.matches("add.rn.f32x2").count(), subtracted.matches("sub.rn.f32x2").count());
        assert_eq!(subtracted.matches("add.rn.f32x2").count(), 0);
        assert_ne!(correct, exclusive);

        // Only the cotangent needs another product. One thread records 64 pairs of query rows.
        let products = [correct, scaled].map(|ptx| ptx.matches("mul.rn.f32x2").count());
        assert_eq!(products[1], products[0] + 64);
    }
}
