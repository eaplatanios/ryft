use std::collections::BTreeSet;

use ryft_core::{ArrayOperation, ComparisonDirection, DataType, InstructionId, MaxOperation, ReductionKind, ValueId};
use ryft_kernels::{KernelParameterAccess, VerifiedKernel};

use crate::kernels::ptx::attention::bindings::{
    MATRIX_AXES, Window, bind_length, compared, comparison, cover, in_front_of_length, is_product, is_source,
    matrix_windows, reduced, sampled_visits, validate_product, validate_signature, validate_window, without_padding,
    written,
};
use crate::kernels::ptx::attention::dataflow::{Affine, Dataflow, Result, mismatch, one};
use crate::kernels::ptx::attention::definitions::FORWARD_PARAMETERS;
use crate::kernels::ptx::attention::forward::{self, ForwardFormulas, RowPosition, RowShift};
use crate::kernels::ptx::attention::forward_registers;
use crate::kernels::ptx::attention::workload::{
    Array, CHANNELS, HEADS_PER_GROUP, Mask, ProductMemory, TILE_ROWS, Tiles, Workload,
};
use crate::kernels::ptx::portable::{Elementwise, ElementwiseArithmetic, ElementwiseSource};
use crate::kernels::ptx::types::{Pair, Subnormals};
use crate::kernels::ptx::values::{Predicate, Value};

/// Axes of a source with one column, whose elements belong to the rows of the result.
const QUERY_AXES: [Option<usize>; 2] = [Some(0), None];

/// Formulas and mask of a forward definition whose other parts match the schedule of the PTX kernel.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ForwardBindings {
    /// Boundary between visible and hidden keys of a causal mask.
    visibility: Option<Visibility>,

    /// Formulas that choose the shift of a row.
    shifts: ShiftFormulas,

    /// Term that turns a score in base two into the exponent of its probability, from the shift of its row.
    offset: Elementwise,

    /// Factor from a score to the exponent of its probability.
    slope: f32,

    /// Logarithm of the sum of exponentials from the last shift and the sum of the probabilities.
    log_normalizer: Elementwise,

    /// Implementation of the exponentials.
    exponentials: Exponentials,

    /// Factor that normalizes a row from the sum of its probabilities.
    row_scale: Elementwise,

    /// Output from the sums of the values and [`Self::row_scale`].
    output: Elementwise,
}

impl ForwardBindings {
    /// Matches a definition with the parameters [`FORWARD_PARAMETERS`] against the schedule of a workload.
    ///
    /// The schedule treats the first block of keys separately and skips a factor of one. The definition has to give
    /// the same results without these special cases.
    ///
    /// For [`Mask::Lengths`], a work tile without tokens computes nothing that matters, because the schedule and the
    /// definition replace all of its results.
    ///
    /// # Errors
    ///
    /// Returns an error that names the first part of the definition that the schedule does not implement.
    pub(crate) fn new(kernel: VerifiedKernel<'_>, workload: &Workload, exponentials: Exponentials) -> Result<Self> {
        let mut flow = Dataflow::new(kernel)?;
        let tiles = workload.tiles();
        let is_causal = workload.mask() == Mask::Causal;
        let grid = match workload.mask() {
            Mask::Causal => vec![workload.key_value_heads(), workload.tokens() / tiles.forward_keys(), 2],
            Mask::Lengths { .. } => vec![workload.key_value_heads(), workload.tokens() / tiles.forward_tokens()],
        };

        let access = KernelParameterAccess::WriteOnly;
        bind_length(&mut flow, workload)?;
        validate_signature(&flow, workload, &grid, &FORWARD_PARAMETERS, 3, |_| access)?;
        let (entry, body) = (flow.entry(), flow.body());

        // The output needs the final sums, the logarithm needs the final shift, and both need the final row sum.
        let (mut output, mut order) = written(&mut flow, &FORWARD_PARAMETERS, Array::Output)?;
        let (mut logarithm, mut positions) = written(&mut flow, &FORWARD_PARAMETERS, Array::LogNormalizer)?;
        let mut tokens = Vec::new();
        if !is_causal {
            if !order.is_sorted() || !positions.is_sorted() {
                return Err(mismatch("padding", "a selection after the last change of the layout"));
            }

            let shape = [forward::TILE_TOKENS, HEADS_PER_GROUP * CHANNELS];
            let rounded = flow.rounded(output)?;
            let (value, output_tokens) = without_padding(&mut flow, rounded, 0.0, &[0], shape)?;
            (output, order) = flow.arrangement(value)?;
            let shape = [HEADS_PER_GROUP, forward::TILE_TOKENS];
            let (value, logarithm_tokens) = without_padding(&mut flow, logarithm, f32::NEG_INFINITY, &[1], shape)?;
            (logarithm, positions) = flow.arrangement(value)?;
            tokens.extend([output_tokens, logarithm_tokens]);
        }

        let is_log_order = |(index, row): (u32, &u32)| {
            let (head, token) = (index / tiles.forward_tokens(), index % tiles.forward_tokens());
            *row == token * HEADS_PER_GROUP + head
        };

        if !order.is_sorted() {
            return Err(mismatch("output", "the query rows in their order"));
        }

        if !(0..).zip(&positions).all(is_log_order) {
            return Err(mismatch("log normalizer", "the query rows, transposed after the last computation"));
        }

        let output = if is_causal { flow.rounded(output)? } else { output };
        let results = flow.results();
        let uses = results.iter().map(|result| [output, logarithm].map(|value| flow.depends(value, *result, &[])));
        let uses = uses.collect::<Vec<_>>();
        let carry = |pattern, subject| one((0..uses.len()).filter(|index| uses[*index] == pattern), subject);
        let sums = carry([true, false], "sum of the values")?;
        let shift = carry([false, true], "shift")?;
        let total = carry([true, true], "sum of the probabilities")?;

        // Both sums use the same factor and the same probabilities, which are rounded for the product only.
        let [factor, term] = flow.scaled_sum(sums)?;
        let [total_factor, term_total] = flow.scaled_sum(total)?;
        let probability = reduced(&mut flow, term_total, ReductionKind::Sum)?;
        let product = flow.producer(term).filter(|id| is_product(&flow, *id));
        let product = product.ok_or_else(|| mismatch("sum of the values", "a matrix product"))?;
        let rounded = flow.input(product, 0);
        if factor != total_factor || flow.rounded(rounded)? != probability {
            return Err(flow.unsupported(product, "the factor and the probabilities of the row sum"));
        }

        let score = flow.find(body, "product of the queries and keys", |operation, id| {
            matches!(operation, ArrayOperation::Dot(_)) && id != product
        })?;

        let matrices = products(&mut flow, tiles, score, product)?;

        // The mask compares integers. The other comparison decides whether the shift stays the same.
        let compares = |flow: &Dataflow, subject, data_type| {
            flow.find(body, subject, |operation, id| {
                matches!(operation, ArrayOperation::Compare(_))
                    && flow.shape(flow.input(id, 0)).is_some_and(|(actual, _)| actual == data_type)
            })
        };

        let mask = compares(&flow, "mask", DataType::U32)?;
        let is_kept = compares(&flow, "choice of the shift", DataType::F32)?;
        let visits = match workload.mask() {
            Mask::Causal => None,
            Mask::Lengths { .. } => Some(flow.visits_for_length(forward::sequence_key_blocks)?),
        };

        let boundary = match workload.mask() {
            Mask::Causal => Boundary::Row(Visibility::new(&mut flow, tiles, mask)?),
            Mask::Lengths { .. } => {
                let keys = in_front_of_length(&mut flow, mask, &[1], [tiles.forward_rows(), tiles.forward_keys()])?;
                Boundary::Length { keys, tokens }
            }
        };

        let (score, mask) = (flow.output(score), flow.output(mask));

        // The maximum covers the shift and this block of keys. Hidden scores are negative infinity.
        let [previous, next] = flow.state(shift);
        let maximum = flow.find(
            body,
            "maximum",
            |operation, _| matches!(operation, ArrayOperation::Max(maximum) if *maximum == MaxOperation::default()),
        )?;

        flow.claim(maximum)?;
        let others = [0, 1].map(|position| flow.input(maximum, position));
        let others = others.into_iter().filter(|input| *input != previous);
        let highest = one(others, "maximum of the scores")?;
        let statistic = Some((DataType::F32, vec![tiles.forward_rows() as usize, 1]));
        if [previous, highest].iter().any(|value| flow.shape(*value) != statistic) {
            return Err(flow.unsupported(maximum, "one `F32` number for each query row"));
        }

        let scores = reduced(&mut flow, highest, ReductionKind::Max)?;
        let masked = |visible| {
            let sources = [(score, ElementwiseSource::Input), (mask, ElementwiseSource::Condition(visible))];
            flow.formula(&sources, scores, ElementwiseArithmetic::default())
        };

        let (visible, hidden) = (masked(true)?, masked(false)?);
        if !is_source(&visible, 0) || hidden.constant() != Some(f32::NEG_INFINITY) {
            return Err(mismatch("maximum", "the visible scores"));
        }

        cover(&mut flow, &[&visible, &hidden]);

        let start = flow.formula(&[], flow.start(shift), ElementwiseArithmetic::default())?;
        if start.constant() != Some(f32::NEG_INFINITY) {
            return Err(mismatch("shift", "a start at negative infinity"));
        }

        cover(&mut flow, &[&start]);
        let maximum = flow.output(maximum);
        let shifts = ShiftFormulas::new(&mut flow, [previous, maximum, next, factor], is_kept)?;

        let arithmetic = ElementwiseArithmetic::default().with_base_two().with_fused_sums();
        let formula = |visible| {
            let sources = [
                (score, ElementwiseSource::Input),
                (next, ElementwiseSource::Input),
                (mask, ElementwiseSource::Condition(visible)),
            ];

            flow.formula(&sources, probability, arithmetic)
        };

        let (visible, hidden) = (formula(true)?, formula(false)?);
        if hidden.constant() != Some(0.0) {
            return Err(mismatch("probability", "zero for hidden keys, with a factor of the score up to one"));
        }

        if [visible.axes(0), visible.axes(1)] != [MATRIX_AXES, QUERY_AXES] {
            return Err(mismatch("probability", "the shift of the query row"));
        }

        let exponent = visible.exponent().and_then(|exponent| exponent.slope_and_offset(0));
        let (slope, offset) = exponent.ok_or_else(|| {
            mismatch("probability", "the exponential of a score with a factor up to one plus an offset")
        })?;

        cover(&mut flow, &[&visible, &hidden]);

        // The reciprocal is computed once for each row.
        let [sums, shift, total] = [sums, shift, total].map(|carry| results[carry]);
        let reciprocal = flow.find(entry, "reciprocal of the row sum", |operation, id| {
            matches!(operation, ArrayOperation::Div(_)) && flow.depends(flow.output(id), total, &[])
        })?;

        let reciprocal = flow.output(reciprocal);
        let arithmetic = arithmetic.with_approximate_reciprocals();
        let formula = |sources: &[ValueId], value| {
            let sources = sources.iter().map(|source| (*source, ElementwiseSource::Input)).collect::<Vec<_>>();
            flow.formula(&sources, value, arithmetic)
        };

        let log_normalizer = formula(&[shift, total], logarithm)?;
        let row_scale = formula(&[total], reciprocal)?;
        let normalized = formula(&[sums, reciprocal], output)?;
        if [normalized.axes(0), normalized.axes(1)] != [MATRIX_AXES, QUERY_AXES]
            || [log_normalizer.axes(0), log_normalizer.axes(1), row_scale.axes(0)] != [MATRIX_AXES; 3]
        {
            return Err(mismatch("output", "the statistics of the query row"));
        }

        cover(&mut flow, &[&log_normalizer, &row_scale, &normalized]);

        let windows = matrix_windows(&mut flow, &FORWARD_PARAMETERS, &matrices)?;
        let visits = visits.map_or_else(|| flow.visits(), Ok)?;
        flow.finish()?;
        validate_work_tiles(&flow, workload, visits, &windows, &boundary)?;
        let visibility = match boundary {
            Boundary::Row((visibility, _)) => Some(visibility),
            Boundary::Length { .. } => None,
        };

        Ok(Self { visibility, shifts, offset, slope, exponentials, log_normalizer, row_scale, output: normalized })
    }
}

impl ForwardFormulas for ForwardBindings {
    fn visible_keys<'k>(&self, position: RowPosition<'k>) -> Value<'k, i32> {
        let Visibility { key, tile, key_block } = self.visibility.expect("only a causal mask depends on the row");
        let [key, tile, key_block] = [key, tile / key, key_block / key].map(|rows| rows as u32);
        let token = position.tile() * tile + position.row() / key;
        (token + 1 - position.key_block() * key_block).reinterpret()
    }

    fn shift<'k>(&self, previous: Option<Value<'k, f32>>, maximum: Value<'k, f32>) -> RowShift<'k> {
        // Every row sees a key in its first block. The maximum is therefore finite unless the scores overflow, and
        // this selection does not replace it. It only affects the code that `ptxas` generates. Without it, version
        // 13.4.92 emits a kernel that takes 8% longer for 32,768 tokens.
        let candidate = maximum.not_equal(f32::NEG_INFINITY).select(maximum, 0.0);
        let Some(previous) = previous else { return RowShift::new(maximum, candidate, None) };

        let (inputs, shifts) = ([previous, candidate], &self.shifts);
        let is_kept = shifts.distance.evaluate(&inputs).greater_than_or_equal(shifts.threshold);
        let factor = is_kept.select(1.0, shifts.factor.evaluate(&inputs));
        RowShift::new(is_kept.select(previous, maximum), is_kept.select(previous, candidate), Some(factor))
    }

    fn probability<'k>(
        &self,
        is_emulated: bool,
        scores: Value<'k, Pair<f32>>,
        shift: Value<'k, f32>,
    ) -> Value<'k, Pair<f32>> {
        // The offset is the same for the whole row, so both elements of a pair can use one register. It does not
        // depend on the scores, which are the first input.
        let offset = self.offset.evaluate(&[shift; 2]);
        let exponents = scores.mul_add(Pair::new(self.slope, self.slope), offset.pair(offset));
        match self.exponentials {
            Exponentials::Hardware => {
                let [first, second] = exponents.unpack();
                first.exp2(Subnormals::Flush).pair(second.exp2(Subnormals::Flush))
            }
            Exponentials::Polynomial => forward::power_of_two(is_emulated, exponents),
        }
    }

    fn needs_correction<'k>(&self, factor: Value<'k, f32>) -> Predicate<'k> {
        factor.not_equal(1.0)
    }

    fn log_normalizer<'k>(&self, reference: Value<'k, f32>, row_sum: Value<'k, f32>) -> Value<'k, f32> {
        self.log_normalizer.evaluate(&[reference, row_sum])
    }

    fn row_scale<'k>(&self, row_sum: Value<'k, f32>) -> Value<'k, f32> {
        self.row_scale.evaluate(&[row_sum])
    }

    fn output<'k>(&self, sums: Value<'k, Pair<f32>>, row_scale: Value<'k, f32>) -> Value<'k, Pair<f32>> {
        self.output.evaluate(&[sums, row_scale.pair(row_scale)])
    }
}

/// Implementation of the exponentials of the forward pass. The definition contains an exponential in every case, and
/// the caller chooses how the kernel computes it.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Exponentials {
    /// Hardware approximation in every column. The B200 has few units for it, so in the attention benchmark the forward
    /// pass took 8 to 14% longer than with [`Self::Polynomial`].
    Hardware,

    /// Cubic polynomial in 16 of 128 columns and the hardware approximation in the others, like FlashAttention-4.
    /// The relative error of the polynomial stays below 1e-4 for finite results. A probability that exceeds the range
    /// of `f32` becomes an arbitrary number instead of infinity. On DGX Spark, the schedule uses the hardware
    /// approximation in every column, so this is the same as [`Self::Hardware`].
    Polynomial,
}

/// Formulas that choose the shift of a row in the forward pass. Their inputs are the previous shift and the maximum.
#[derive(Clone, Debug, PartialEq)]
struct ShiftFormulas {
    /// Distance of the shift from the maximum, in the unit of [`Self::threshold`].
    distance: Elementwise,

    /// Smallest distance for which the shift stays the same.
    threshold: f32,

    /// Factor for earlier sums when the shift changes.
    factor: Elementwise,
}

impl ShiftFormulas {
    /// Extracts and covers the formulas of the next shift and of the factor from the previous shift and the maximum.
    /// `is_kept` is the comparison that decides between the last two.
    fn new(
        flow: &mut Dataflow,
        [previous, maximum, next, factor]: [ValueId; 4],
        is_kept: InstructionId,
    ) -> Result<Self> {
        if comparison(flow, is_kept) != Some(ComparisonDirection::GreaterThanOrEqual) {
            return Err(flow.unsupported(is_kept, "a shift that stays the same from some distance on"));
        }

        flow.claim(is_kept)?;

        let [distance, threshold] = [0, 1].map(|position| flow.input(is_kept, position));
        let condition = flow.output(is_kept);
        let formula = |source, kept, value| {
            let sources = [
                (previous, source),
                (maximum, ElementwiseSource::Input),
                (condition, ElementwiseSource::Condition(kept)),
            ];

            flow.formula(&sources, value, ElementwiseArithmetic::default().with_base_two())
        };

        let distance_formula = formula(ElementwiseSource::Input, true, distance)?;
        let threshold_formula = formula(ElementwiseSource::Input, true, threshold)?;
        let (kept, changed) =
            (formula(ElementwiseSource::Input, true, next)?, formula(ElementwiseSource::Input, false, next)?);
        let kept_factor = formula(ElementwiseSource::Input, true, factor)?;
        let factor_formula = formula(ElementwiseSource::Input, false, factor)?;

        // Before the first block, the shift is negative infinity. The first maximum then always replaces it, and the
        // factor for the empty sums is zero.
        let first = ElementwiseSource::Number(f32::NEG_INFINITY);
        let first_distance = formula(first, false, distance)?.constant();
        let first_factor = formula(first, false, factor)?.constant();
        let threshold = threshold_formula.constant();
        let threshold = threshold.filter(|threshold| first_distance.is_some_and(|distance| distance < *threshold));
        let (Some(threshold), Some(0.0), Some(1.0), true, true) =
            (threshold, first_factor, kept_factor.constant(), is_source(&kept, 0), is_source(&changed, 1))
        else {
            return Err(flow.unsupported(is_kept, "a shift that keeps its value or becomes the maximum"));
        };

        let formulas = [&distance_formula, &factor_formula];
        if formulas.iter().any(|formula| [0, 1].map(|index| formula.axes(index)) != [MATRIX_AXES; 2]) {
            return Err(flow.unsupported(is_kept, "statistics of the same row"));
        }

        cover(flow, &[&distance_formula, &threshold_formula, &kept, &changed, &kept_factor, &factor_formula]);
        Ok(Self { distance: distance_formula, threshold, factor: factor_formula })
    }
}

/// Condition for visible keys in a definition.
#[derive(Clone, Debug)]
enum Boundary {
    /// Boundary that depends on the query row. The second value is the distance of the first query row from the first
    /// key, as a function of the grid and the visit.
    Row((Visibility, Affine)),

    /// Length of the sequence.
    Length {
        /// Positions of the keys.
        keys: Affine,

        /// Positions of the query tokens for each result that depends on them.
        tokens: Vec<Affine>,
    },
}

/// Boundary between visible and hidden keys as a function of the [`RowPosition`], in query rows.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct Visibility {
    /// Rows from one key to the next. It divides the other two.
    key: i64,

    /// Rows from one work tile to the next.
    tile: i64,

    /// Rows from one block of keys to the next.
    key_block: i64,
}

impl Visibility {
    /// Matches a comparison of keys with query rows, and covers it. The second result is the distance of the first
    /// query row from the first key, as a function of the grid and the visit.
    fn new(flow: &mut Dataflow, tiles: Tiles, mask: InstructionId) -> Result<(Self, Affine)> {
        if comparison(flow, mask) != Some(ComparisonDirection::LessThanOrEqual) {
            return Err(flow.unsupported(mask, "keys that are visible from their own query rows on"));
        }

        flow.claim(mask)?;
        let shape = [tiles.forward_rows(), tiles.forward_keys()];
        let (keys, rows) = (compared(flow, mask, 0, &[1], shape)?, compared(flow, mask, 1, &[0], shape)?);

        // The grid splits the work tile into a pair and a half, and the blocks of keys start with the one of the pair.
        let distance = rows.without(Affine::ELEMENT) - keys.without(Affine::ELEMENT);
        let this = Self {
            key: keys.coefficient(Affine::ELEMENT),
            tile: distance.coefficient(2),
            key_block: distance.coefficient(Affine::VISIT),
        };

        if rows.coefficient(Affine::ELEMENT) != 1
            || [this.key, this.tile, this.key_block].iter().any(|rows| *rows <= 0)
            || this.tile % this.key != 0
            || this.key_block % this.key != 0
        {
            return Err(flow.unsupported(mask, "a boundary that only depends on the query row and the key"));
        }

        Ok((this, distance))
    }
}

/// Checks and covers the two products of the forward pass. Returns the matrices that they read, except the
/// probabilities.
fn products(
    flow: &mut Dataflow,
    tiles: Tiles,
    score: InstructionId,
    output: InstructionId,
) -> Result<Vec<(Array, ValueId, Option<[u32; 2]>)>> {
    let mut matrices = Vec::new();
    for (kind, id) in [(forward::Product::Score, score), (forward::Product::Output, output)] {
        let (left, right, contracted) = kind.operands();
        let (axes, columns) = match contracted {
            forward::Dimension::Channels => ([1, 1], CHANNELS),
            forward::Dimension::Keys => ([1, 0], tiles.forward_keys()),
        };

        validate_product(flow, id, [[tiles.forward_rows(), columns], [tiles.forward_keys(), CHANNELS]], axes)?;
        flow.claim(id)?;
        for (position, operand) in [left, right].into_iter().enumerate() {
            let (array, block) = match operand {
                forward::Operand::Query => (Array::Query, None),
                forward::Operand::Key => (Array::Key, Some([tiles.forward_keys(), CHANNELS])),
                forward::Operand::Value => (Array::Value, Some([tiles.forward_keys(), CHANNELS])),
                forward::Operand::Probability => continue,
            };

            matrices.push((array, flow.input(id, position), block));
        }
    }

    Ok(matrices)
}

/// Compares the visits, windows and mask of a forward definition with the schedule at every point of the grid, and
/// checks that the launch computes every point once.
fn validate_work_tiles(
    flow: &Dataflow,
    workload: &Workload,
    visits: Affine,
    windows: &[Window],
    boundary: &Boundary,
) -> Result<()> {
    let (tiles, columns) = (workload.tiles(), workload.forward_grid()[0]);
    let mut points = BTreeSet::new();
    for block in 0..workload.forward_grid().into_iter().product() {
        let (tile, head) = match workload.product_memory() {
            ProductMemory::TensorMemory => {
                let work_tile = forward::work_tile(workload, block);

                // The second stage continues with the rows after the first one.
                let [token, next_token] = [0, 1].map(|stage| forward::first_token(work_tile.tile(), stage));
                if token != work_tile.tile() * tiles.forward_tokens()
                    || (next_token - token) * forward::STAGES as u32 != tiles.forward_tokens()
                {
                    return Err(mismatch("window", "consecutive stages"));
                }

                (work_tile.tile(), work_tile.key_value_head())
            }
            ProductMemory::Registers => (forward_registers::work_tile(workload, block % columns), block / columns),
        };

        let coordinates = match boundary {
            Boundary::Row(_) => [head, tile / 2, tile % 2],
            Boundary::Length { .. } => [head, tile, 0],
        };

        let mut point = [0; Affine::VARIABLES];
        point[..3].copy_from_slice(&coordinates.map(i64::from));
        if !points.insert((tile, head)) {
            return Err(mismatch("grid", "one block for each work tile"));
        }

        let token = tile * tiles.forward_tokens();

        for (parameter, array) in FORWARD_PARAMETERS.into_iter().enumerate() {
            let tile = match array {
                Array::Key | Array::Value => None,
                Array::LogNormalizer => {
                    Some(([head * HEADS_PER_GROUP, token], [HEADS_PER_GROUP, tiles.forward_tokens()]))
                }
                _ => {
                    let channels = HEADS_PER_GROUP * CHANNELS;
                    Some(([token, head * channels], [tiles.forward_tokens(), channels]))
                }
            };

            validate_window(flow, workload, parameter, array, &point[..flow.grid().len()], tile)?;
        }

        let samples = match boundary {
            Boundary::Row(_) => {
                let count = forward::key_blocks(tile);
                (0..count).map(|visit| [count, visit]).collect()
            }
            Boundary::Length { .. } => sampled_visits(1, workload.tokens() / TILE_ROWS),
        };

        for [count, visit] in samples {
            // The schedule starts with the last block of keys.
            (point[Affine::VISITS], point[Affine::VISIT]) = (i64::from(count), i64::from(visit));
            if visits.at(&point) != i64::from(count) {
                return Err(mismatch("loop", "the blocks of keys up to the work tile"));
            }

            let key_block = count - 1 - visit;
            let start = i64::from((key_block * tiles.forward_keys() * workload.key_value_heads() + head) * CHANNELS);
            let is_inside = |window: &Window| window.column.at(&point) <= window.last_column;
            if windows.iter().any(|window| window.start.at(&point) != start || !is_inside(window)) {
                return Err(mismatch("window", "the block of keys and values of the visit"));
            }

            if !flow.is_exact(&point) {
                return Err(mismatch("window", "complete tiles and indices that do not wrap around"));
            }

            let (visibility, distance) = match boundary {
                Boundary::Row(boundary) => boundary,
                Boundary::Length { keys, tokens } => {
                    let is_token = |token: &Affine| token.at(&point) == i64::from(forward::first_token(tile, 0));
                    if keys.at(&point) != i64::from(key_block * TILE_ROWS) || !tokens.iter().all(is_token) {
                        return Err(mismatch("mask", "the positions of the keys and queries in the sequence"));
                    }

                    continue;
                }
            };

            // The first row sees a key in the first visit, and every row sees all keys afterwards.
            let distance = distance.at(&point);
            let rows = if visit == 0 { 0 } else { visibility.key * i64::from(tiles.forward_keys() - 1) };
            let expected = i64::from(tile) * visibility.tile - i64::from(key_block) * visibility.key_block;
            if distance != expected || distance < rows {
                return Err(mismatch("mask", "visible keys after the first visit"));
            }

            // The number of visible keys is one more than the position of the last one.
            if distance / visibility.key + i64::from(tiles.forward_rows()) > i64::from(i32::MAX) {
                return Err(mismatch("mask", "a number of visible keys that fits into `i32`"));
            }
        }
    }

    if points.len() != (workload.tokens() / tiles.forward_tokens() * workload.key_value_heads()) as usize {
        return Err(mismatch("grid", "one block for each work tile"));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    // The kernel macro requires literal constants.
    #![allow(clippy::approx_constant)]

    use ryft_core::ArrayType;
    use ryft_macros::kernel;

    use crate::kernels::ptx::attention::bindings::backward::tests::backward_definition;
    use crate::kernels::ptx::attention::bindings::statistics::tests::statistics_definition;
    use crate::kernels::ptx::attention::bindings::tests::describe;
    use crate::kernels::ptx::attention::graph::Kernel;
    use crate::kernels::ptx::targets::Target;

    use super::*;

    /// Forward definition that is correct if `DEFECT` is zero and `SPLIT` is one. Any other `DEFECT` selects one
    /// change that the schedule does not implement, or that has to change its formulas. If `SPLIT` is two, the queries
    /// of the only key/value head have twice as many rows with half as many channels. Their windows start at the same
    /// positions but contain other elements.
    #[kernel(
        crate = "ryft_kernels",
        grid(head = keys.shape()[1] / 128, pair = queries.shape()[0] / 128 / SPLIT, half = 2),
    )]
    fn altered_forward<const DEFECT: usize, const SPLIT: usize>(
        #[input(
            data_type = BF16,
            rank = 2,
            block = [64 * SPLIT, 512 / SPLIT],
            start = [(pair * 2 + half) * 64, head * 512],
        )]
        queries: &Array,
        #[input(data_type = BF16, rank = 2)] keys: &Array,
        #[input(data_type = BF16, rank = 2)] values: &Array,
        #[output(
            data_type = F32,
            shape = [queries.shape()[1] * SPLIT / 128, queries.shape()[0] / SPLIT],
            block = [4, 64],
            index = [head, pair * 2 + half],
        )]
        log_normalizers: &mut Array,
        #[output(
            data_type = BF16,
            shape = [queries.shape()[0] / SPLIT, queries.shape()[1] * SPLIT],
            block = [64, 512],
            index = [pair * 2 + half, head],
        )]
        outputs: &mut Array,
    ) {
        let query = queries.load().reshape([256, 128]);
        let key_tiles = keys.tiles([128, 128]).pad(0.0);
        let value_tiles = values.tiles([128, 128]).pad(0.0);
        let last = pair as u32;
        #[specialize]
        let count = if DEFECT == 1 { last } else { last + 1u32 };

        let mut shift = (-1.0f32 / 0.0f32).broadcast([256, 1], []);
        let mut sums = zeros::<f32>([256, 128]);
        #[specialize]
        let mut total = if DEFECT == 2 { full::<f32>([256, 1], 1.0) } else { zeros::<f32>([256, 1]) };
        let mut visit = 0u32;
        #[bound(queries.shape()[0] / 128 / SPLIT)]
        while visit < count {
            #[specialize]
            let key_tile = if DEFECT == 3 { visit } else { last - visit };
            let key = key_tiles.load([key_tile, head]);
            let value = value_tiles.load([key_tile, head]);
            #[specialize]
            let key_rows = if DEFECT == 14 {
                (((iota::<u32>(128) + key_tile * 128u32) as u8) as u32) * 4u32
            } else if DEFECT == 15 {
                (iota::<u32>(1) + key_tile * 128u32) * 4u32
            } else if DEFECT == 16 {
                iota::<u32>(128) * 3u32 + key_tile * 512u32 + iota::<u32>(1)
            } else if DEFECT == 21 {
                iota::<u32>(128) + key_tile * 128u32
            } else {
                (iota::<u32>(128) + key_tile * 128u32) * 4u32
            };

            let columns = key_rows.broadcast([256, 128], [1]);
            let first_row = (last * 2u32 + (half as u32)) * 256u32;
            #[specialize]
            let query_rows = if DEFECT == 4 {
                iota::<u32>(256) + last * 512u32
            } else if DEFECT == 17 {
                ((iota::<u32>(256) + first_row) as bf16) as u32
            } else if DEFECT == 18 {
                iota::<u32>(1) + first_row
            } else if DEFECT == 21 {
                iota::<u32>(256) + first_row * 1310720u32
            } else {
                iota::<u32>(256) + first_row
            };

            let rows = query_rows.broadcast([256, 128], [0]);
            #[specialize]
            let mask = if DEFECT == 5 { columns < rows } else { columns <= rows };

            #[specialize]
            let hidden = if DEFECT == 6 { 0.0f32 / 1.0f32 } else { -1.0f32 / 0.0f32 };
            let scores = select(mask, query.dot::<f32>(key, contracting = ([1], [1])), hidden);
            let highest = scores.max_keep_dims([1]);
            #[specialize]
            let candidate =
                if DEFECT == 19 { highest.reshape([64, 4]).transpose([1, 0]).reshape([256, 1]) } else { highest };
            let maximum = shift.maximum(candidate);
            #[specialize]
            let threshold = if DEFECT == 7 { -4.0f32 / 1.0f32 } else { -8.0f32 / 1.0f32 };
            #[specialize]
            let scale = if DEFECT == 23 { 0.125f32 / 1.0f32 } else { 1.0f32 / 1.0f32 };
            let next = select((shift - maximum) * scale * 1.442695f32 >= threshold, shift, maximum);
            #[specialize]
            let factor = if DEFECT == 8 { (next - shift).exp() } else { ((shift - next) * scale).exp() };
            #[specialize]
            let weight = if DEFECT == 9 { (scores - maximum).exp() } else { (scores * scale - next * scale).exp() };
            let rounded = weight as bf16;
            #[specialize]
            let addend = if DEFECT == 10 { rounded as f32 } else { weight };
            #[specialize]
            let source = if DEFECT == 11 { key } else { value };
            sums = sums * factor + rounded.dot::<f32>(source);
            let row_sum = addend.sum_keep_dims([1]);
            #[specialize]
            let mass =
                if DEFECT == 20 { row_sum.reshape([64, 4]).transpose([1, 0]).reshape([256, 1]) } else { row_sum };
            total = total * factor + mass;
            shift = next;
            visit += 1u32;
        }

        #[specialize]
        let logarithm = if DEFECT == 12 {
            shift - total.log()
        } else if DEFECT == 23 {
            shift * 0.125f32 + total.log()
        } else {
            shift + total.log()
        };

        let transposed = logarithm.reshape([64, 4]).transpose([1, 0]);
        #[specialize]
        let stored = if DEFECT == 22 { transposed * 2.0f32 } else { transposed };
        log_normalizers.store(stored);
        let normalized = (sums * (1.0f32 / total)) as bf16;
        #[specialize]
        let output = if DEFECT == 13 {
            normalized.reshape([4, 64, 128]).transpose([1, 0, 2]).reshape([64, 512])
        } else {
            normalized.reshape([64, 512])
        };

        outputs.store(output);
    }

    /// Matches [`altered_forward`] against the schedule.
    fn bind<const DEFECT: usize>() -> std::result::Result<ForwardBindings, (String, String)> {
        bind_split::<DEFECT, 1>(2)
    }

    /// Matches [`altered_forward`] with the given number of key/value heads against the schedule.
    fn bind_split<const DEFECT: usize, const SPLIT: usize>(
        heads: u32,
    ) -> std::result::Result<ForwardBindings, (String, String)> {
        let workload = Workload::new(512, 4 * heads, heads, 128).unwrap();
        let queries = ArrayType::new_static(DataType::BF16, [512 * SPLIT, 512 * heads as usize / SPLIT]);
        let keys = ArrayType::new_static(DataType::BF16, [512, 128 * heads as usize]);
        let definition = altered_forward::definition::<DEFECT, SPLIT>(&queries, &keys, &keys).unwrap();
        ForwardBindings::new(definition.verify().unwrap(), &workload, Exponentials::Hardware).map_err(describe)
    }

    #[test]
    fn test_forward_bindings_new() {
        let expected = bind::<0>().unwrap();
        bind_split::<0, 1>(1).unwrap();
        for (name, result, operation, capability) in [
            ("one visit less", bind::<1>(), "loop", "the blocks of keys up to the work tile"),
            ("total starts at one", bind::<2>(), "while", "sums that start at zero"),
            ("visits reversed", bind::<3>(), "compare", "a boundary that only depends on the query row and the key"),
            ("mask of the pair", bind::<4>(), "compare", "a boundary that only depends on the query row and the key"),
            ("own token hidden", bind::<5>(), "compare", "keys that are visible from their own query rows on"),
            ("hidden score zero", bind::<6>(), "maximum", "the visible scores"),
            ("factor inverted", bind::<8>(), "compare", "a shift that keeps its value or becomes the maximum"),
            ("weight from the maximum", bind::<9>(), "max", "an elementwise operation"),
            ("row sum rounded", bind::<10>(), "dot", "the factor and the probabilities of the row sum"),
            ("keys as values", bind::<11>(), "tile_load", "blocks of 128 by 128 in Value"),
            ("output rows permuted", bind::<13>(), "output", "the query rows in their order"),
            ("keys wrap in `u8`", bind::<14>(), "window", "complete tiles and indices that do not wrap around"),
            ("mask of one key", bind::<15>(), "broadcast", "one `U32` element for each of 128 positions"),
            (
                "two vectors added",
                bind::<16>(),
                "add",
                "integer inputs with one element for each result or a single one",
            ),
            (
                "rows rounded to `bf16`",
                bind::<17>(),
                "convert_element_type",
                "integer inputs with one element for each result or a single one",
            ),
            ("mask of one row", bind::<18>(), "broadcast", "one `U32` element for each of 256 positions"),
            ("maxima permuted", bind::<19>(), "reduce", "a reduction whose results stay in the order of the rows"),
            ("row sums permuted", bind::<20>(), "reduce", "a reduction whose results stay in the order of the rows"),
            ("boundary beyond `i32`", bind::<21>(), "mask", "a number of visible keys that fits into `i32`"),
            (
                "logarithm scaled after its transposition",
                bind::<22>(),
                "log normalizer",
                "the query rows, transposed after the last computation",
            ),
            ("queries reshaped", bind_split::<0, 2>(1), "parameters", "the type bf16[512, 512] of Query"),
        ] {
            assert_eq!(result, Err((operation.to_string(), capability.to_string())), "{name}");
        }

        // These only change formulas, so the kernel has to change with them.
        let changed = bind::<7>().unwrap();
        let shifts = ShiftFormulas { threshold: -4.0, ..expected.shifts.clone() };
        assert_eq!(changed, ForwardBindings { shifts, ..expected.clone() });
        let changed = bind::<12>().unwrap();
        assert_ne!(changed.log_normalizer, expected.log_normalizer);
        assert_eq!(ForwardBindings { log_normalizer: expected.log_normalizer.clone(), ..changed }, expected);
        assert_eq!(bind::<23>().unwrap().slope, 0.125 * expected.slope);
    }

    // Changed formulas have to reach the instructions.
    #[test]
    fn test_forward_bindings_schedule() {
        let workload = Workload::new(512, 8, 2, 128).unwrap();
        for (bindings, threshold) in
            [(bind::<0>(), "0fc1000000"), (bind::<7>(), "0fc0800000"), (bind::<23>(), "0fc1000000")]
        {
            let program = forward::schedule(&workload, &bindings.unwrap()).unwrap();
            let program = program.verify(Target::Sm100a).unwrap().emit(None).unwrap();
            let comparisons = program.text().lines().filter(|line| line.contains("setp.ge.f32"));
            assert!(comparisons.map(|line| line.contains(threshold)).eq([true]));
        }
    }

    // The complete pass must use the caller's shift threshold, even when the workload and all shapes are unchanged.
    #[test]
    fn test_forward_bindings_schedule_in_pass() {
        let workload = Workload::new(512, 8, 2, 128).unwrap();
        let queries = ArrayType::new_static(DataType::BF16, [512, 1024]);
        let keys = ArrayType::new_static(DataType::BF16, [512, 256]);
        let forward = altered_forward::definition::<7, 1>(&queries, &keys, &keys).unwrap();
        let statistics = statistics_definition::<0, 0>();
        let backward = backward_definition::<0, 0, 0>(&workload);
        let pass = workload
            .lower(
                forward.verify().unwrap(),
                statistics.verify().unwrap(),
                backward.verify().unwrap(),
                Exponentials::Hardware,
            )
            .unwrap();

        let (stage, program) = pass.programs().next().unwrap();
        assert_eq!(stage, Kernel::Forward);
        let ptx = program.emit(None).unwrap();
        let comparisons = ptx.text().lines().filter(|line| line.contains("setp.ge.f32"));
        assert!(comparisons.map(|line| line.contains("0fc0800000")).eq([true]));
    }
}
