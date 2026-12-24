//! Grouped-query attention shared by the text decoders. Construct pairwise distances and visibility only for the
//! queries being evaluated.

use ryft_core::{
    Add, And, ArrayMemberType, ArrayOperations, CapturePlacementContext, Compare, Condition, ConvertElementType,
    DataType, Div, Domain, DomainTracer, DotDimensionNumbers, FillLike, GatherDimensionNumbers, GatherOptions,
    MeshContext, Mul, NamedAxes, NestedTracer, NestedTracingContext, Or, Parameter, Parameterized, ProgramError, Rem,
    RematerializeOperation, Reshape, Scan, ScanOptions, Slice, Sub, TopK, Transpose, Typed, Value, ZeroLike,
    rematerialize, scan,
};
use ryft_macros::Parameterized as ParameterizedDerive;

use crate::DecoderInputs;
use crate::layers::{self, static_shape};

/// Maximum number of queries in a score matrix. Each query still normalizes over all of its eligible keys.
pub(crate) const QUERY_BLOCK_SIZE: usize = 128;

/// Number of keys in a global score tile. Use a whole number of query blocks so a causal block can determine its last
/// reachable tile from its index.
#[cfg(not(test))]
const KEY_BLOCK_SIZE: usize = 1024;

/// Smaller key tiles keep the eager reference backend fast in the schedule tests, and they are still a whole number of
/// query blocks.
#[cfg(test)]
const KEY_BLOCK_SIZE: usize = 256;

/// Default byte budget for one direct score matrix. Scores are held in `F32` even with `BF16` projections. This
/// allows 8,192 keys for 128 queries and 32 query heads in one batch row. Masks, probabilities and gradients can
/// require additional workspace.
pub(crate) const DEFAULT_ATTENTION_SCORE_BUDGET: usize = 128 * 1024 * 1024;

/// Position metadata for one attention layout. Negative positions denote padding or unwritten cache slots.
pub(crate) struct AttentionMask<V> {
    /// Absolute positions of the queries within each document, of shape `[batch, queries]`.
    query_positions: V,

    /// Positions of the keys in attention order, of shape `[batch, keys]`.
    key_positions: V,

    /// Physical ring slots in chronological order for a causal read over several blocks.
    history_slots: Option<V>,

    /// Document identifiers for packed sequences. Each cached row holds only one document.
    segments: Option<V>,

    /// Positive identifiers admit later keys from the same visual group.
    groups: Option<V>,

    /// Offset of the current chunk in the keys. Updated caches can start at a different slot in every row.
    offset: Option<usize>,
}

impl<V: ArrayOperations> AttentionMask<V>
where
    V::Type: ArrayMemberType,
{
    /// Builds the mask of a packed input, whose validated positions are contiguous within each document. Positive
    /// `groups` identifiers admit later keys from the same visual group.
    pub(crate) fn packed(inputs: &DecoderInputs<V>, groups: Option<&V>) -> Result<Self, ProgramError> {
        let positions = inputs.valid().select(inputs.positions(), &inputs.positions().fill_like(-1i32)?)?;
        Ok(Self {
            query_positions: positions.clone(),
            key_positions: positions,
            history_slots: None,
            segments: Some(inputs.segments().clone()),
            groups: groups.cloned(),
            offset: Some(0),
        })
    }

    /// Reads an updated cache in which the slot index is the absolute position.
    pub(crate) fn prefix(positions: &V, valid: &V, capacity: usize) -> Result<Self, ProgramError> {
        let batch = static_shape(positions)?[0];
        let queries = valid.select(positions, &positions.fill_like(-1i32)?)?;
        let keys = queries.slice_axis(1, 0, 1, 1)?.broadcast_to([batch, capacity])?.iota_like(1, DataType::I32)?;
        Ok(Self {
            query_positions: queries,
            key_positions: keys,
            history_slots: None,
            segments: None,
            groups: None,
            offset: None,
        })
    }

    /// Reads a circular cache. A single query can read the updated ring. Longer chunks read the original ring followed
    /// by the chunk, since the final write can evict keys needed by earlier queries.
    pub(crate) fn ring(
        positions: &V,
        valid: &V,
        lengths: &V,
        capacity: usize,
        groups: Option<&V>,
    ) -> Result<Self, ProgramError> {
        let shape = static_shape(positions)?;
        let (batch, length) = (shape[0], shape[1]);
        let queries = valid.select(positions, &positions.fill_like(-1i32)?)?;
        let width = lengths.fill_like(capacity as i32)?;
        let slots = lengths.broadcast_to([batch, capacity])?.iota_like(1, DataType::I32)?;

        // A signed remainder can be negative. Wrap it without adding the capacity to a positive position.
        let wrap = |index: &V| {
            let zero = index.zero_like()?;
            let adjustment = index.less_than(&zero)?.select(&slots.fill_like(capacity as i32)?, &zero)?;
            Add::add(index, &adjustment)
        };

        // Only a causal scan can narrow each block to a slice of the history. Order the old ring once for that scan.
        // Negative positions precede the first write and stay masked.
        let (keys, history_slots) = if length > QUERY_BLOCK_SIZE && groups.is_none() {
            let keys = Add::add(&Sub::sub(lengths, &width)?, &slots)?;
            let indices = wrap(&Rem::rem(&keys, &width)?)?.reshape([batch, capacity, 1])?;
            (keys, Some(indices))
        } else {
            // Work modulo the capacity before subtracting slots to avoid overflow near the position limit.
            let last = if length == 1 { queries.clone() } else { Sub::sub(lengths, &lengths.one_like()?)? };
            let distance = Sub::sub(&Rem::rem(&last, &width)?, &slots)?;
            let keys = Sub::sub(&last, &wrap(&distance)?)?;
            (keys.maximum(&keys.fill_like(-1i32)?)?, None)
        };
        if length == 1 {
            return Ok(Self {
                query_positions: queries,
                key_positions: keys,
                history_slots,
                segments: None,
                groups: None,
                offset: None,
            });
        }

        let groups = groups.map(|groups| keys.zero_like()?.concatenate_with([groups], 1)).transpose()?;
        let keys = keys.concatenate_with([&queries], 1)?;
        Ok(Self {
            query_positions: queries,
            key_positions: keys,
            history_slots,
            segments: None,
            groups,
            offset: Some(capacity),
        })
    }

    /// Returns the absolute positions of the queries within each document, of shape `[batch, queries]`, which are
    /// negative for padding.
    #[inline]
    pub(crate) fn query_positions(&self) -> &V {
        &self.query_positions
    }

    /// Returns the positions of the keys in attention order, of shape `[batch, keys]`, which are negative for padding
    /// and unwritten cache slots.
    #[inline]
    pub(crate) fn key_positions(&self) -> &V {
        &self.key_positions
    }

    /// Returns the document identifiers of a packed input, which the queries and the keys share, or [`None`] for a
    /// cache, whose rows hold one document each.
    #[inline]
    pub(crate) fn segments(&self) -> Option<&V> {
        self.segments.as_ref()
    }

    /// Joins the original ring and the new chunk in the same order as their positions.
    pub(crate) fn extend_history(&self, history: &V, chunk: &V) -> Result<V, ProgramError> {
        let Some(slots) = &self.history_slots else {
            return history.concatenate_with([chunk], 1);
        };

        let shape = static_shape(history)?;
        let dimensions =
            GatherDimensionNumbers::new(vec![2, 3], vec![1], vec![1]).with_batching_dimensions(vec![(0, 0)]);
        history
            .gather(slots, &dimensions, &[1, 1, shape[2], shape[3]], &GatherOptions::new())?
            .concatenate_with([chunk], 1)
    }

    /// Reads the projected queries, keys and values, optionally with relative features, a relative table and a sink.
    /// `query` and `key` must have the same data type, which is also the data type of their contraction. The scores
    /// are then converted to `F32` and multiplied by `scale`, the probabilities are rounded to the data type of `value`
    /// before the value contraction, and the result has that data type. Pass `F32` queries and keys to accumulate the
    /// scores in `F32`.
    pub(crate) fn attend(
        &self,
        query: &V,
        key: &V,
        value: &V,
        scale: f64,
        window: Option<usize>,
        score_budget: usize,
        relative: Option<(&V, &V, &V)>,
    ) -> Result<V, ProgramError>
    where
        V: DecoderOperations,
    {
        let groups = match (&self.groups, self.offset) {
            (Some(groups), Some(offset)) if offset > 0 => {
                Some(groups.slice_axis(1, offset, static_shape(groups)?[1], 1)?)
            }
            _ => self.groups.clone(),
        };
        let queries = Queries {
            vectors: query.clone(),
            positions: self.query_positions.clone(),
            segments: self.segments.clone(),
            groups,
            relative: relative.map(|(features, _, sink)| (features.clone(), sink.clone())),
        };
        let keys = Keys {
            vectors: key.clone(),
            values: value.clone(),
            positions: self.key_positions.clone(),
            segments: self.segments.clone(),
            groups: self.groups.clone(),
        };
        let table = relative.map(|(_, table, _)| table.clone());
        V::attend(queries, keys, table, scale, window, self.offset, score_budget)?
            .reshape(static_shape(query)?.as_slice())
    }
}

/// Array operations used by the text decoders, including structured loops and gradient checkpointing. Implemented
/// automatically for Ryft's eager arrays and their tracing and differentiation contexts.
pub trait DecoderOperations: ArrayOperations + TopK + BlockAttention {}

impl<V: ArrayOperations + TopK + BlockAttention> DecoderOperations for V {}

/// Projected queries of one block with their positions, segments, visual groups and optional relative features and
/// sink. The query and key axes are independent. Stack every aligned input with its own axis so the body sees the same
/// types on the short path and inside a scan.
#[derive(Clone, PartialEq, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
pub struct Queries<P: Parameter> {
    /// Query vectors, of shape `[batch, queries, heads, size]`. The projection splits heads into key heads and groups.
    vectors: P,

    /// Absolute positions of the queries within each document, of shape `[batch, queries]`.
    positions: P,

    /// Document identifiers of the queries for packed sequences.
    segments: Option<P>,

    /// Visual group identifiers of the queries, where positive identifiers admit later keys from the same group.
    groups: Option<P>,

    /// Relative features and sink logits of the queries, present only when relative scores are added.
    relative: Option<(P, P)>,
}

impl<V: ArrayOperations> Queries<V>
where
    V::Type: ArrayMemberType,
{
    /// Splits the query heads into key heads and groups, and projects the relative features once per query and
    /// distance. The table is widened before the scan so block gradients accumulate in `f32` before being rounded back
    /// to the parameter precision.
    fn project(mut self, heads: usize, table: Option<&V>, compute_type: DataType) -> Result<Self, ProgramError> {
        let shape = static_shape(&self.vectors)?;
        self.vectors = self.vectors.reshape([shape[0], shape[1], heads, shape[2] / heads, shape[3]])?;
        if let (Some((relative, sink)), Some(table)) = (&mut self.relative, table) {
            *relative = V::einsum("btnr,rs->btns", [&*relative, table])?
                .convert_element_type(compute_type)?
                .convert_element_type(DataType::F32)?;
            let shape = static_shape(&self.vectors)?;
            *sink = sink.reshape([shape[0], shape[1], shape[2], shape[3], 1])?.transpose([0, 2, 3, 1, 4])?;
        }
        Ok(self)
    }

    /// Computes scores multiplied by `scale` and visibility for one rectangle of the attention matrix.
    fn scores(&self, keys: &Keys<V>, scale: f64, window: Option<usize>) -> Result<(V, V), ProgramError> {
        let shape = static_shape(&self.vectors)?;
        let (batch, length, heads, group) = (shape[0], shape[1], shape[2], shape[3]);
        let count = static_shape(&keys.positions)?[1];
        let query = |array: &V| array.reshape([batch, length, 1]);
        let key = |array: &V| array.reshape([batch, 1, count]);
        let positions = query(&self.positions)?;
        let slots = key(&keys.positions)?;
        let distance = Sub::sub(&positions, &slots)?;
        let mut visible = distance.greater_than_or_equal(&distance.zero_like()?)?;
        if let (Some(groups), Some(other)) = (&self.groups, &keys.groups) {
            let group = query(groups)?;
            let visual = And::and(&group.greater_than(&group.zero_like()?)?, &group.equal(&key(other)?)?)?;
            visible = Or::or(&visible, &visual)?;
        }
        if let Some(window) = window {
            visible = And::and(&visible, &distance.less_than(&distance.fill_like(window as i32)?)?)?;
        }
        if let (Some(segments), Some(other)) = (&self.segments, &keys.segments) {
            visible = And::and(&visible, &query(segments)?.equal(&key(other)?)?)?;
        }
        let valid = And::and(
            &positions.greater_than_or_equal(&positions.zero_like()?)?,
            &slots.greater_than_or_equal(&slots.zero_like()?)?,
        )?;
        let visible = And::and(&visible, &valid)?
            .reshape([batch, 1, 1, length, count])?
            .broadcast_to([batch, heads, group, length, count])?;

        // Putting keys first lets XLA keep the key dimension contiguous through the softmax.
        let scores =
            V::einsum("bskd,btkgd->bkgts", [&keys.vectors, &self.vectors])?.convert_element_type(DataType::F32)?;
        let scores = if scale == 1.0 { scores } else { layers::scale(&scores, scale)? };
        let Some((relative, _)) = &self.relative else {
            return Ok((scores, visible));
        };

        // Add relative scores after scaling. Clip masked gathers and exclude distances beyond the table.
        let extent = static_shape(relative)?[3];
        let dimensions =
            GatherDimensionNumbers::new(vec![2], vec![3], vec![3]).with_batching_dimensions(vec![(0, 0), (1, 1)]);
        let in_band = distance
            .less_than(&distance.fill_like(extent as i32)?)?
            .convert_element_type(DataType::F32)?
            .reshape([batch, length, 1, count])?;
        let indices = distance.clamp(&distance.zero_like()?, &distance.fill_like((extent - 1) as i32)?)?;
        let relative = relative.gather(
            &indices.reshape([batch, length, count, 1])?,
            &dimensions,
            &[1, 1, heads * group, 1],
            &GatherOptions::new(),
        )?;
        let relative = Mul::mul(&relative, &in_band)?
            .transpose([0, 2, 1, 3])?
            .reshape([batch, heads, group, length, count])?;
        Ok((Add::add(&scores, &relative)?, visible))
    }

    /// Returns the attention output of these queries over all `keys` at once, used when the scores of the query block
    /// fit. The probabilities are rounded to the data type of the values before the value contraction.
    fn direct(&self, keys: &Keys<V>, scale: f64, window: Option<usize>) -> Result<V, ProgramError> {
        let (scores, visible) = self.scores(keys, scale, window)?;
        let compute_type = keys.values.r#type().as_array_type()?.data_type();
        let weights = if let Some((_, sink)) = &self.relative {
            let sink_visible = visible.slice_axis(4, 0, 1, 1)?.fill_like(true)?;
            scores
                .concatenate_with([sink], 4)?
                .masked_softmax(&visible.concatenate_with([&sink_visible], 4)?, 4)?
                .slice_axis(4, 0, static_shape(&keys.positions)?[1], 1)?
        } else {
            scores.masked_softmax(&visible, 4)?
        };
        V::einsum("bkgts,bskd->btkgd", [&weights.convert_element_type(compute_type)?, &keys.values])
    }

    /// Returns the per-row maximum and shifted exponential sum of the visible scores of one tile.
    fn statistics(&self, keys: &Keys<V>, scale: f64, window: Option<usize>) -> Result<(V, V), ProgramError> {
        let (scores, visible) = self.scores(keys, scale, window)?;
        let scores = visible.select(&scores, &scores.fill_like(f32::NEG_INFINITY)?)?;

        // An entirely masked tile contributes zero. A finite lower bound avoids subtracting two infinities.
        let maximum = scores.reduce_max(&[4])?;
        let maximum = maximum.maximum(&maximum.fill_like(f32::MIN)?)?;
        let shift = maximum.stop_gradient()?.expand_dimensions(4)?;
        let sum = Sub::sub(&scores, &shift)?.exp()?.reduce_sum(&[4], None)?;
        Ok((maximum, sum))
    }

    /// Returns the `f32` partial value contraction of one tile, normalized by the final `maximum` and logarithmic
    /// `correction` of every row. The probabilities are rounded to the data type of the values before the contraction.
    fn contract(
        &self,
        keys: &Keys<V>,
        scale: f64,
        window: Option<usize>,
        maximum: &V,
        correction: &V,
    ) -> Result<V, ProgramError> {
        let (scores, visible) = self.scores(keys, scale, window)?;
        let shifted = Sub::sub(&scores, &maximum.expand_dimensions(4)?)?;
        let logits = Sub::sub(&shifted, &correction.expand_dimensions(4)?)?;
        let weights = visible.select(&logits, &logits.fill_like(f32::NEG_INFINITY)?)?.exp()?;
        let weights = weights.convert_element_type(keys.values.r#type().as_array_type()?.data_type())?;
        let dimensions = DotDimensionNumbers::new(vec![4], vec![1], vec![0, 1], vec![0, 2]);
        weights
            .dot_with_accumulation_type(&keys.values, &dimensions, DataType::F32)?
            .transpose([0, 3, 1, 2, 4])
    }
}

/// Keys and values with the metadata that determines their visibility.
#[derive(Clone, PartialEq, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
pub struct Keys<P: Parameter> {
    /// Key vectors, of shape `[batch, keys, key heads, size]`.
    vectors: P,

    /// Value vectors, of shape `[batch, keys, key heads, size]`.
    values: P,

    /// Positions of the keys in attention order, of shape `[batch, keys]`.
    positions: P,

    /// Document identifiers of the keys for packed sequences.
    segments: Option<P>,

    /// Visual group identifiers of the keys.
    groups: Option<P>,
}

/// Blockwise attention of projected queries over keys. Keep the tracing requirements on the operation that builds the
/// loops.
pub trait BlockAttention: ArrayOperations {
    /// Returns the attention output of `queries` over `keys`. The schedule reads all keys at once when the score matrix
    /// of a query block fits `score_budget` and scans key blocks otherwise.
    ///
    /// # Parameters
    ///
    ///   - `table`: Relative table that projects the relative features of `queries`, if any.
    ///   - `scale`: Factor that multiplies the scores before any relative scores are added.
    ///   - `window`: Number of most recent positions that each query can see, or `None` for global attention.
    ///   - `offset`: Offset of the current chunk in the keys, or `None` when it differs between rows.
    ///   - `score_budget`: Byte budget for one direct score matrix.
    fn attend(
        queries: Queries<Self>,
        keys: Keys<Self>,
        table: Option<Self>,
        scale: f64,
        window: Option<usize>,
        offset: Option<usize>,
        score_budget: usize,
    ) -> Result<Self, ProgramError>;
}

impl<V: ArrayOperations> BlockAttention for V
where
    V::Type: ArrayMemberType + 'static,
    V::Domain: Scan
        + NamedAxes
        + MeshContext
        + CapturePlacementContext
        + Domain<Operation: From<RematerializeOperation<V::Type>>>,
    DomainTracer<V::Domain>: ArrayOperations + Typed<Type = V::Type>,
    Queries<V>: KeyAttention<V>,
    Queries<DomainTracer<V::Domain>>: KeyAttention<DomainTracer<V::Domain>>,
{
    fn attend(
        queries: Queries<V>,
        keys: Keys<V>,
        table: Option<V>,
        scale: f64,
        window: Option<usize>,
        offset: Option<usize>,
        score_budget: usize,
    ) -> Result<V, ProgramError> {
        let shape = static_shape(&queries.vectors)?;
        let length = shape[1];
        let heads = static_shape(&keys.vectors)?[2];
        let count = static_shape(&keys.positions)?[1];
        let (table, compute_type) = match table {
            Some(table) => {
                (Some(table.convert_element_type(DataType::F32)?), table.r#type().as_array_type()?.data_type())
            }
            None => (None, DataType::F32),
        };

        // A visual group can admit later keys beyond the causal block.
        let local = window.zip(offset).filter(|_| keys.groups.is_none());
        let tiled = local.is_none() && use_key_blocks(shape[0], length, shape[2], count, score_budget);

        if length <= QUERY_BLOCK_SIZE {
            let queries = queries.project(heads, table.as_ref(), compute_type)?;
            if tiled {
                return queries.tiled(keys, scale, window, None);
            }
            if count > KEY_BLOCK_SIZE {
                // A short chunk can read a long cache without entering the checkpointed query loop. Recompute its
                // scores too, so the pullback only needs the projections and metadata.
                return rematerialize(
                    |(queries, keys): (Queries<DomainTracer<V::Domain>>, Keys<DomainTracer<V::Domain>>)| {
                        queries.direct(&keys, scale, window)
                    },
                )
                .call((queries, keys));
            }
            return queries.direct(&keys, scale, window);
        }

        let local_slice = local.and_then(|(window, offset)| local_key_slice(window, offset, count));
        let inputs = queries.try_map_parameters(|array| stack(&array, QUERY_BLOCK_SIZE))?;
        let block = rematerialize(
            |(index, queries, Memory { keys, table }): (
                DomainTracer<V::Domain>,
                Queries<DomainTracer<V::Domain>>,
                Memory<DomainTracer<V::Domain>>,
            )| {
                let queries = queries.project(heads, table.as_ref(), compute_type)?;
                if tiled {
                    return queries.tiled(keys, scale, window, Some(index));
                }

                let keys = if let Some((offset, width)) = local_slice {
                    let start = Mul::mul(&index, &index.fill_like(QUERY_BLOCK_SIZE as i64)?)?;
                    let start = Add::add(&start, &start.fill_like(offset)?)?;
                    keys.try_map_parameters(|array| slice_sequence(&array, &start, width))?
                } else {
                    keys
                };
                queries.direct(&keys, scale, window)
            },
        );
        let (_, output) = scan(
            |index, memory, queries| {
                let output = block.call((index, queries, memory.clone()))?;
                Ok((memory, output))
            },
            Memory { keys, table },
            inputs,
            ScanOptions::new(),
        )?;

        // Undo the leading block axis and drop the padding of the final block.
        let padded = [shape[0], length.next_multiple_of(QUERY_BLOCK_SIZE), heads, shape[2] / heads, shape[3]];
        let output = output.transpose([1, 0, 2, 3, 4, 5])?.reshape(padded.as_slice())?;
        if padded[1] == length { Ok(output) } else { output.slice_axis(1, 0, length, 1) }
    }
}

/// Carry of the query block scan, i.e., the keys and the optional relative table that every block reads.
#[derive(Clone, PartialEq, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
struct Memory<P: Parameter> {
    /// Keys and values of the whole sequence or cache.
    keys: Keys<P>,

    /// Relative table, widened to `f32`, when relative scores are added.
    table: Option<P>,
}

/// Optional keys of the key block scan. The carry holds an unaligned cache that each iteration slices in place, and the
/// scanned inputs hold disjoint stacked key blocks. The other one of the two is `None`.
#[derive(Clone, PartialEq, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
struct KeyBlocks<P: Parameter>(Option<Keys<P>>);

impl<V: ArrayOperations> KeyBlocks<V>
where
    V::Type: ArrayMemberType,
{
    /// Returns the keys of the block at `index`, which is either the provided stacked block or a slice of the cache.
    /// The last slice clamps to the end of the cache. Hide any overlap with the previous block so that an incomplete
    /// block never requires padding the entire cache.
    fn block(&self, index: &V, block: Self) -> Result<Keys<V>, ProgramError> {
        if let Some(block) = block.0 {
            return Ok(block);
        }

        let cache = self.0.as_ref().unwrap();
        let count = static_shape(&cache.positions)?[1];
        let start = Mul::mul(index, &index.fill_like(KEY_BLOCK_SIZE as i64)?)?;
        let mut keys = cache.clone().try_map_parameters(|array| slice_sequence(&array, &start, KEY_BLOCK_SIZE))?;
        let overlap = Sub::sub(&start, &start.fill_like((count - KEY_BLOCK_SIZE) as i64)?)?;
        let slots = keys.positions.iota_like(1, DataType::I64)?;
        let valid = slots.greater_than_or_equal(&overlap)?;
        keys.positions = valid.select(&keys.positions, &keys.positions.fill_like(-1i32)?)?;
        Ok(keys)
    }
}

/// Inclusive key block bounds shared by both passes. Only packed documents have a lower bound.
#[derive(Clone, PartialEq, ParameterizedDerive)]
#[ryft(crate = "ryft_core")]
struct KeyBlockRange<P: Parameter> {
    /// Index of the first reachable key block, if the queries have a lower bound.
    first: Option<P>,

    /// Index of the last reachable key block.
    last: P,
}

impl<V: Parameter + Compare + And> KeyBlockRange<V> {
    /// Returns whether the key block at `index` lies within these bounds.
    fn contains(&self, index: &V) -> Result<V, ProgramError> {
        let active = index.less_than_or_equal(&self.last)?;
        match &self.first {
            Some(first) => And::and(&index.greater_than_or_equal(first)?, &active),
            None => Ok(active),
        }
    }
}

/// A predicate indicating whether this tile is reachable, followed by its queries and keys.
type Tile<V> = (V, Queries<V>, Keys<V>);

/// Attention of one query block that scans the key dimension. Checkpoint each tile so that the reverse scan does not
/// stack score matrices across iterations.
trait KeyAttention<V: ArrayOperations> {
    /// Returns the attention output of these queries over `keys` with a two pass softmax over key blocks. `index` is
    /// the index of the query block within the query block scan, or `None` for a single short chunk. The result has the
    /// data type of the values.
    fn tiled(&self, keys: Keys<V>, scale: f64, window: Option<usize>, index: Option<V>) -> Result<V, ProgramError>;
}

impl<V: ArrayOperations> KeyAttention<V> for Queries<V>
where
    V::Type: ArrayMemberType + 'static,
    V::Domain: Scan
        + NamedAxes
        + MeshContext
        + CapturePlacementContext
        + Domain<Operation: From<RematerializeOperation<V::Type>>>,
    DomainTracer<V::Domain>: ArrayOperations + Typed<Type = V::Type>,
    NestedTracer<V::Domain>: ArrayOperations + Typed<Type = V::Type> + Value<Domain = NestedTracingContext<V::Domain>>,
    DomainTracer<V::Domain>: Condition,
    NestedTracer<<DomainTracer<V::Domain> as Value>::Domain>: ArrayOperations + Typed<Type = V::Type>,
{
    fn tiled(&self, keys: Keys<V>, scale: f64, window: Option<usize>, index: Option<V>) -> Result<V, ProgramError> {
        let count = static_shape(&keys.positions)?[1];
        let blocks = count.div_ceil(KEY_BLOCK_SIZE);
        let value_type = keys.values.r#type().as_array_type()?.data_type();

        // Feed disjoint blocks to the scan so that reverse mode writes their gradients directly. Stack them inside the
        // query checkpoint to avoid saving a copy per query block. An unaligned cache would need a padded copy even for
        // a single query, so slice it in place instead.
        let (cache, inputs) = if keys.segments.is_none() && !count.is_multiple_of(KEY_BLOCK_SIZE) {
            (KeyBlocks(Some(keys)), KeyBlocks(None))
        } else {
            (KeyBlocks(None), KeyBlocks(Some(keys.try_map_parameters(|array| stack(&array, KEY_BLOCK_SIZE))?)))
        };

        // A visual group can include later keys. Otherwise stop at the physical end of the query block for packed
        // inputs or at the largest occupied position for a cache.
        let packed_index = index.filter(|_| self.segments.is_some());
        let last = if self.groups.is_some() {
            self.positions
                .reduce_max(&[0, 1])?
                .fill_like((blocks - 1) as i32)?
                .convert_element_type(DataType::I64)?
        } else if let Some(index) = &packed_index {
            Div::div(index, &index.fill_like((KEY_BLOCK_SIZE / QUERY_BLOCK_SIZE) as i64)?)?
        } else {
            let end = self.positions.reduce_max(&[0, 1])?.convert_element_type(DataType::I64)?;
            Div::div(&end, &end.fill_like(KEY_BLOCK_SIZE as i64)?)?
        };
        let first = packed_index.map(|index| first_key_block(&index, &self.positions)).transpose()?;
        let bounds = KeyBlockRange { first, last };

        // Normalize each tile relative to its own maximum. Only these two scalars per row and tile survive the first
        // pass. Combine them in the same coordinate system as the largest score.
        let statistics = rematerialize(|(active, queries, keys): Tile<DomainTracer<V::Domain>>| {
            active.condition(
                |(queries, keys)| queries.statistics(&keys, scale, window),
                |(queries, _)| {
                    let zero = queries
                        .vectors
                        .slice_axis(4, 0, 1, 1)?
                        .squeeze([4])?
                        .transpose([0, 2, 3, 1])?
                        .convert_element_type(DataType::F32)?
                        .zero_like()?;
                    Ok((zero.fill_like(f32::MIN)?, zero))
                },
                (queries, keys),
            )
        });
        let (_, (maxima, mut sums)) = scan(
            |index, (queries, bounds, cache), block| {
                let keys = cache.block(&index, block)?;
                let result = statistics.call((bounds.contains(&index)?, queries.clone(), keys))?;
                Ok(((queries, bounds, cache), result))
            },
            (self.clone(), bounds.clone(), cache.clone()),
            inputs.clone(),
            ScanOptions::new().with_iteration_count(blocks),
        )?;

        // The shift in each tile sum cancels when we rescale it below. Stop its gradient at both uses. Eager
        // differentiation needs the maximum returned by the conditional to remain differentiable, and the learned sink
        // must still contribute to the gradient.
        let mut maxima = maxima.stop_gradient()?;

        // A zero sink adds one score to the denominator, independent of the number of blocks.
        if let Some((_, sink)) = &self.relative {
            let sink = sink.squeeze([4])?.expand_dimensions(0)?;
            maxima = maxima.concatenate_with([&sink], 0)?;
            sums = sums.concatenate_with([&sink.one_like()?], 0)?;
        }
        let maximum = maxima.reduce_max(&[0])?.stop_gradient()?;
        let sum = Mul::mul(&sums, &Sub::sub(&maxima, &maximum)?.exp()?)?.reduce_sum(&[0], None)?;
        let empty = sum.equal(&sum.zero_like()?)?;
        let correction = empty.select(&sum.one_like()?, &sum)?.log()?;

        // Rounding each probability to the value data type before the value contraction needs the final normalizer, so
        // a second pass applies it. Accumulate the partial contractions in `f32`.
        let contract = rematerialize(
            |((active, queries, keys), maximum, correction): (
                Tile<DomainTracer<V::Domain>>,
                DomainTracer<V::Domain>,
                DomainTracer<V::Domain>,
            )| {
                active.condition(
                    |(queries, keys, maximum, correction)| {
                        queries.contract(&keys, scale, window, &maximum, &correction)
                    },
                    |(queries, _, _, _)| queries.vectors.zero_like()?.convert_element_type(DataType::F32),
                    (queries, keys, maximum, correction),
                )
            },
        );
        let zero = self.vectors.zero_like()?.convert_element_type(DataType::F32)?;
        let ((_, _, _, _, _, output), ()) = scan(
            |index, (queries, bounds, cache, maximum, correction, output), block| {
                let keys = cache.block(&index, block)?;
                let active = bounds.contains(&index)?;
                let part = contract.call(((active, queries.clone(), keys), maximum.clone(), correction.clone()))?;
                Ok(((queries, bounds, cache, maximum, correction, Add::add(&output, &part)?), ()))
            },
            (self.clone(), bounds, cache, maximum, correction, zero),
            inputs,
            ScanOptions::new().with_iteration_count(blocks),
        )?;
        output.convert_element_type(value_type)
    }
}

/// Returns the start and width of the first local key slice, or `None` when the whole sequence fits. Put the masked
/// alignment columns before the visible keys. Otherwise, the last full block's slice runs past the end and shifts left,
/// changing the reduction order across prefill chunks.
fn local_key_slice(window: usize, offset: usize, count: usize) -> Option<(i64, usize)> {
    let history = (window - 1).next_multiple_of(16);
    let width = history + QUERY_BLOCK_SIZE;
    (width < count).then_some((offset as i64 - history as i64, width))
}

/// Returns whether a scan over key blocks bounds the score matrix of the largest query block within `budget`. The
/// schedule is selected before tracing the loop. A key scan always allocates at least one full tile, even for a partial
/// block.
fn use_key_blocks(batch: usize, queries: usize, heads: usize, keys: usize, budget: usize) -> bool {
    let scores = batch.saturating_mul(queries.min(QUERY_BLOCK_SIZE)).saturating_mul(heads).saturating_mul(keys);
    keys > KEY_BLOCK_SIZE && scores > budget / size_of::<f32>()
}

/// Splits the sequence axis into blocks and moves the block index ahead of the batch.
pub(crate) fn stack<V: ArrayOperations>(array: &V, size: usize) -> Result<V, ProgramError>
where
    V::Type: ArrayMemberType,
{
    let mut shape = static_shape(array)?;
    let count = shape[1].div_ceil(size);
    let padding = count * size - shape[1];
    let array = if padding == 0 {
        array.clone()
    } else {
        // Negative positions hide padded keys and queries. Features must be zero, including values multiplied by zero
        // attention probabilities.
        let ones = vec![1usize; shape.len()];
        let scalar = array.slice(&vec![0; shape.len()], &ones, &ones)?.reshape([])?;
        let fill = if array.r#type().as_array_type()?.data_type() == DataType::I32 {
            scalar.fill_like(-1i32)?
        } else {
            scalar.zero_like()?
        };
        let zero = vec![0; shape.len()];
        let mut high = zero.clone();
        high[1] = padding as i64;
        array.pad(&fill, &zero, &high, &vec![0; shape.len()])?
    };
    shape[1] = size;
    shape.insert(1, count);
    array.reshape(shape.as_slice())?.swap_axes(0, 1)
}

/// Slices `size` positions of the sequence axis starting at `start`, clamping a negative start to zero.
fn slice_sequence<V: ArrayOperations>(array: &V, start: &V, size: usize) -> Result<V, ProgramError>
where
    V::Type: ArrayMemberType,
{
    let mut shape = static_shape(array)?;
    shape[1] = size;
    let mut starts = vec![start.zero_like()?; shape.len()];
    starts[1] = start.clone();
    array.dynamic_slice_with_negative_indices(&starts, &shape, false)
}

/// Returns the first key block reachable from a packed query block. The first query in each row belongs to its earliest
/// document. The largest position gives the earliest start across rows.
fn first_key_block<V: ArrayOperations>(index: &V, positions: &V) -> Result<V, ProgramError>
where
    V::Type: ArrayMemberType,
{
    let start = Mul::mul(index, &index.fill_like(QUERY_BLOCK_SIZE as i64)?)?;
    let position = positions.slice_axis(1, 0, 1, 1)?.reduce_max(&[0, 1])?.convert_element_type(DataType::I64)?;
    let first = Sub::sub(&start, &position)?;
    Div::div(&first, &first.fill_like(KEY_BLOCK_SIZE as i64)?)
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{
        Array, ArrayOperation, ArrayType, Einsum, OneLike, Softmax, TracingContext, Typed, bf16, differentiate_at,
    };
    use ryft_sequences::renderers::RenderedConversation;

    use crate::tests::assert_close;

    use super::*;

    /// Returns a Boolean mask of shape `[1, 1, heads, length, length]` whose element for query `row` and key `column`
    /// is `visible(row, column)`.
    fn dense_mask(length: usize, heads: usize, visible: impl Fn(usize, usize) -> bool) -> Array {
        Array::from_fn_elements(ArrayType::new_static(DataType::Boolean, [1, 1, heads, length, length]), |index| {
            Ok(visible(index / length % length, index % length))
        })
        .unwrap()
    }

    /// Returns the output of the packed attention of `query` over `key` and `value`, followed by the cotangents of the
    /// three inputs for a unit output cotangent.
    fn packed_attention(
        inputs: &DecoderInputs<Array>,
        (query, key, value): (&Array, &Array, &Array),
        window: Option<usize>,
        score_budget: usize,
    ) -> [Array; 4] {
        let (output, pullback) = differentiate_at((query.clone(), key.clone(), value.clone()))
            .with_captures(inputs.clone())
            .vjp(|(query, key, value), inputs| {
                let mask = AttentionMask::packed(&inputs, None)?;
                mask.attend(&query, &key, &value, 1.0, window, score_budget, None)
            })
            .unwrap();
        let (query, key, value) = pullback.apply_materialized(output.one_like().unwrap()).unwrap();
        [output, query, key, value]
    }

    /// Returns the output of a dense masked softmax attention of every query head over one key head, followed by the
    /// cotangents of `query`, `key` and `value` for a unit output cotangent.
    fn dense_attention(visible: &Array, (query, key, value): (&Array, &Array, &Array)) -> [Array; 4] {
        let shape = static_shape(query).unwrap();
        let (length, heads) = (shape[1], shape[2]);
        let (output, pullback) = differentiate_at((query.clone(), key.clone(), value.clone()))
            .with_captures(visible.clone())
            .vjp(|(query, key, value), visible| {
                let query = query.reshape([1, length, 1, heads, 1])?;
                let scores = Einsum::einsum("btkgd,bskd->bkgts", [&query, &key])?;
                let weights = scores.masked_softmax(&visible, 4)?;
                Einsum::einsum("bkgts,bskd->btkgd", [&weights, &value])?.reshape([1, length, heads, 1])
            })
            .unwrap();
        let (query, key, value) = pullback.apply_materialized(output.one_like().unwrap()).unwrap();
        [output, query, key, value]
    }

    /// Asserts that each array of `actual` has the type of the corresponding array of `expected` and elements within a
    /// absolute tolerance of `1e-5`.
    fn assert_attention_close(actual: &[Array; 4], expected: &[Array; 4]) {
        for (actual, expected) in actual.iter().zip(expected) {
            assert_eq!(actual.r#type(), expected.r#type());
            assert_close(&actual.elements::<f32>().unwrap(), &expected.elements::<f32>().unwrap(), 1e-5);
        }
    }

    #[test]
    fn test_attention_mask_ring() {
        // The old ring holds positions [4, 5, 2, 3]. A visual group spans the block boundary.
        let length = QUERY_BLOCK_SIZE + 2;
        let positions = Array::matrix(1, length, (6..6 + length as i32).collect()).unwrap();
        let mut valid = vec![true; length];
        valid[length - 1] = false;
        let valid = Array::matrix(1, length, valid).unwrap();
        let mut groups = vec![0i32; length];
        groups[QUERY_BLOCK_SIZE - 1..].fill(1);
        let groups = Array::matrix(1, length, groups).unwrap();
        let lengths = Array::matrix(1, 1, vec![6i32]).unwrap();
        let mask = AttentionMask::ring(&positions, &valid, &lengths, 4, Some(&groups)).unwrap();

        // Zero logits average the visible positions. The final slot is padding even though it shares the group.
        let query =
            Array::from_fn_elements(ArrayType::new_static(DataType::F32, [1, length, 1, 1]), |_| Ok(0f32)).unwrap();
        let key = Array::from_fn_elements(ArrayType::new_static(DataType::F32, [1, length + 4, 1, 1]), |index| {
            Ok(if index < 4 { [4., 5., 2., 3.][index] } else { (index + 2) as f32 })
        })
        .unwrap();
        let output = mask.attend(&query, &key, &key, 1.0, Some(4), 0, None).unwrap();
        let output = output.elements::<f32>().unwrap();
        assert_eq!(output[0], 4.5);
        assert!((output[QUERY_BLOCK_SIZE - 1] - (QUERY_BLOCK_SIZE + 4) as f32).abs() < 1e-4);
        assert_eq!(output[QUERY_BLOCK_SIZE], QUERY_BLOCK_SIZE as f32 + 4.5);
        assert_eq!(output[length - 1], 0.);
    }

    #[test]
    fn test_attention_mask_extend_history() {
        // The first ring has wrapped, while the second has only one valid slot.
        let length = QUERY_BLOCK_SIZE + 17;
        let lengths = Array::matrix(2, 1, vec![6i32, 1]).unwrap();
        let positions = Array::from_fn_elements(ArrayType::new_static(DataType::I32, [2, length]), |index| {
            Ok(if index < length { 6 + index as i32 } else { 1 + (index - length) as i32 })
        })
        .unwrap();
        let valid = Array::matrix(2, length, vec![true; 2 * length]).unwrap();
        let history = Array::matrix(2, 4, vec![4f32, 5., 2., 3., 0., 99., 99., 99.])
            .unwrap()
            .reshape([2, 4, 1, 1])
            .unwrap();
        let chunk = positions.convert_element_type(DataType::F32).unwrap().reshape([2, length, 1, 1]).unwrap();

        // Zero scores average up to four positions, including across the final partial block.
        let (output, pullback) = differentiate_at(history)
            .with_captures((positions, valid, lengths, chunk))
            .vjp(|history, (positions, valid, lengths, chunk)| {
                let mask = AttentionMask::ring(&positions, &valid, &lengths, 4, None)?;
                let values = mask.extend_history(&history, &chunk)?;
                mask.attend(&chunk.zero_like()?, &values, &values, 1.0, Some(4), 0, None)
            })
            .unwrap();
        let output = output.elements::<f32>().unwrap();
        assert_eq!(output[0], 4.5);
        assert_eq!(output[length], 0.5);
        assert_eq!(output[QUERY_BLOCK_SIZE], QUERY_BLOCK_SIZE as f32 + 4.5);
        assert_eq!(output[2 * length - 1], length as f32 - 1.5);

        // Only the first query in each row contributes. Gradients return to the original physical slots.
        let gradient = Array::from_fn_elements(ArrayType::new_static(DataType::F32, [2, length, 1, 1]), |index| {
            Ok(if index == 0 || index == length { 1f32 } else { 0. })
        })
        .unwrap();
        let history = pullback.apply_materialized(gradient).unwrap();
        assert_eq!(history.elements::<f32>().unwrap(), vec![0.25, 0.25, 0., 0.25, 0.5, 0., 0., 0.]);
    }

    #[test]
    fn test_attention_mask_attend() {
        // Exceed the aligned local slice by one key. The second block spans a document boundary and padding.
        let length = QUERY_BLOCK_SIZE + 17;
        let first = RenderedConversation::new(vec![1; length - 3], vec![false; length - 3]).unwrap();
        let second = RenderedConversation::new(vec![2, 3], vec![false; 2]).unwrap();
        let (inputs, _) = DecoderInputs::pack(&[first, second], length).unwrap();

        let query = Array::from_fn_elements(ArrayType::new_static(DataType::F32, [1, length, 2, 1]), |index| {
            Ok((index % 7) as f32 / 7.)
        })
        .unwrap();
        let key = Array::from_fn_elements(ArrayType::new_static(DataType::F32, [1, length, 1, 1]), |index| {
            Ok((index % 11) as f32 / 11.)
        })
        .unwrap();
        let value = Array::from_fn_elements(key.r#type().as_ref().clone(), |index| Ok((index % 5) as f32)).unwrap();

        // Compare both contractions and their gradients with a single dense softmax. A key shared by different blocks
        // must receive the sum of its contributions.
        let visible = dense_mask(length, 2, |row, column| {
            (row < length - 3) == (column < length - 3) && row < length - 1 && column <= row
        });
        assert_attention_close(
            &packed_attention(&inputs, (&query, &key, &value), None, 0),
            &dense_attention(&visible, (&query, &key, &value)),
        );

        // A local window narrows each query block to a slice of the keys.
        let visible = dense_mask(length, 2, |row, column| {
            (row < length - 3) == (column < length - 3) && row < length - 1 && column <= row && row - column < 4
        });
        assert_attention_close(
            &packed_attention(&inputs, (&query, &key, &value), Some(4), 0),
            &dense_attention(&visible, (&query, &key, &value)),
        );
    }

    #[test]
    fn test_attention_mask_attend_multiple_key_blocks() {
        // Two equally likely keys straddle the block boundary. A third logit belongs to the sink. The earlier logits
        // are far below the maximum. Exponentiating the raw scores would overflow.
        let count = KEY_BLOCK_SIZE + 1;
        let positions = Array::matrix(1, 2, vec![count as i32 - 1, 0i32]).unwrap();
        let valid = Array::matrix(1, 2, vec![true, false]).unwrap();
        let query = Array::matrix(1, 2, vec![1f32, 1.]).unwrap().reshape([1, 2, 1, 1]).unwrap();
        let key = Array::from_fn_elements(ArrayType::new_static(DataType::F32, [1, count, 1, 1]), |index| {
            Ok(if index >= count - 2 { 1024f32 } else { -1024. })
        })
        .unwrap();
        let value = Array::from_fn_elements(ArrayType::new_static(DataType::F32, [1, count, 1, 1]), |index| {
            Ok(if index == count - 1 { 6f32 } else { 3. })
        })
        .unwrap();
        let relative = Array::matrix(1, 2, vec![1f32, 1.]).unwrap().reshape([1, 2, 1, 1]).unwrap();
        let table = Array::matrix(1, 2, vec![0f32, 0.]).unwrap();
        let sink = Array::matrix(1, 2, vec![1024f32, 1024.]).unwrap();

        // Both schedules give the same results. A zero budget scans the key blocks.
        let parameters = (key, value, table, sink);
        let captures = (query, relative, positions, valid);
        for budget in [0, DEFAULT_ATTENTION_SCORE_BUDGET] {
            let (output, pullback) = differentiate_at(parameters.clone())
                .with_captures(captures.clone())
                .vjp(|(key, value, table, sink), (query, relative, positions, valid)| {
                    let mask = AttentionMask::prefix(&positions, &valid, count)?;
                    mask.attend(&query, &key, &value, 1.0, None, budget, Some((&relative, &table, &sink)))
                })
                .unwrap();
            let (key, value, table, sink) = pullback.apply_materialized(output.one_like().unwrap()).unwrap();
            let output = output.elements::<f32>().unwrap();
            assert!((output[0] - 3.).abs() < 1e-5, "{}", output[0]);
            assert_eq!(output[1], 0.);

            // The derivative of a logit is its probability times the difference from the mean.
            let (key, value) = (key.elements::<f32>().unwrap(), value.elements::<f32>().unwrap());
            let (table, sink) = (table.elements::<f32>().unwrap(), sink.elements::<f32>().unwrap());
            assert!(key[count - 2].abs() < 1e-5, "{}", key[count - 2]);
            assert!((key[count - 1] - 1.).abs() < 1e-5, "{}", key[count - 1]);
            assert!((value[count - 2] - 1. / 3.).abs() < 1e-5, "{}", value[count - 2]);
            assert!((value[count - 1] - 1. / 3.).abs() < 1e-5, "{}", value[count - 1]);
            assert!((table[0] - 1.).abs() < 1e-5, "{}", table[0]);
            assert!(table[1].abs() < 1e-5, "{}", table[1]);
            assert!((sink[0] + 1.).abs() < 1e-5, "{}", sink[0]);
            assert_eq!(sink[1], 0.);
        }

        // Both schedules scale the key logits before adding the relative scores. Halving them and adding `512` at
        // distance zero ties the last key with the sink, whereas halving the sum would leave the last key far below it.
        let (key, value, table, sink) = parameters;
        let (query, relative, positions, valid) = captures;
        let mask = AttentionMask::prefix(&positions, &valid, count).unwrap();
        let shifted = Array::matrix(1, 2, vec![512f32, 0.]).unwrap();
        let shifted = Some((&relative, &shifted, &sink));
        let tiled = mask.attend(&query, &key, &value, 0.5, None, 0, shifted).unwrap();
        let direct = mask.attend(&query, &key, &value, 0.5, None, DEFAULT_ATTENTION_SCORE_BUDGET, shifted).unwrap();
        assert_close(&tiled.elements::<f32>().unwrap(), &[3., 0.], 1e-5);
        assert_close(&direct.elements::<f32>().unwrap(), &[3., 0.], 1e-5);

        // Both schedules round the probabilities to `BF16` values and return `BF16` results.
        let value = value.convert_element_type(DataType::BF16).unwrap();
        let relative = Some((&relative, &table, &sink));
        let tiled = mask.attend(&query, &key, &value, 1.0, None, 0, relative).unwrap();
        let direct = mask.attend(&query, &key, &value, 1.0, None, DEFAULT_ATTENTION_SCORE_BUDGET, relative).unwrap();
        assert_eq!(tiled.elements::<bf16>().unwrap(), [bf16::from_f32(3.), bf16::from_f32(0.)]);
        assert_eq!(direct, tiled);
    }

    #[test]
    fn test_attention_mask_attend_packed_key_blocks() {
        // A zero budget scans two key blocks. The second document starts inside the second key block, so the last query
        // block skips the first key block, and the stacked keys are padded to two full blocks. A single query head
        // keeps the dense reference small.
        let length = KEY_BLOCK_SIZE + QUERY_BLOCK_SIZE + 3;
        let boundary = KEY_BLOCK_SIZE + 6;
        let first = RenderedConversation::new(vec![1; boundary], vec![false; boundary]).unwrap();
        let second_length = length - boundary - 1;
        let second = RenderedConversation::new(vec![2; second_length], vec![false; second_length]).unwrap();
        let (inputs, _) = DecoderInputs::pack(&[first, second], length).unwrap();

        let query = Array::from_fn_elements(ArrayType::new_static(DataType::F32, [1, length, 1, 1]), |index| {
            Ok((index % 7) as f32 / 7.)
        })
        .unwrap();
        let key = Array::from_fn_elements(ArrayType::new_static(DataType::F32, [1, length, 1, 1]), |index| {
            Ok((index % 11) as f32 / 11.)
        })
        .unwrap();
        let value = Array::from_fn_elements(key.r#type().as_ref().clone(), |index| Ok((index % 5) as f32)).unwrap();
        let visible = dense_mask(length, 1, |row, column| {
            (row < boundary) == (column < boundary) && row < length - 1 && column <= row
        });
        assert_attention_close(
            &packed_attention(&inputs, (&query, &key, &value), None, 0),
            &dense_attention(&visible, (&query, &key, &value)),
        );
    }

    #[test]
    fn test_attention_mask_attend_staging() {
        // Trace both schedules without allocating inputs. Moving key reshaping outside the checkpoint can silently
        // retain one copy of every key for each query block in `BF16`.
        let trace = |length, capacity: Option<usize>| {
            let count = capacity.unwrap_or(length);
            let query = ArrayType::new_static(DataType::BF16, [1, length, 32, 8]);
            let key = ArrayType::new_static(DataType::BF16, [1, count, 1, 8]);
            let positions = ArrayType::new_static(DataType::I32, [1, length]);
            let valid = ArrayType::new_static(DataType::Boolean, [1, length]);
            let inputs = DecoderInputs::new(positions.clone(), positions.clone(), positions, valid);
            let (_, program) = TracingContext::<Array, ArrayOperation<Array>>::trace(
                |((query, key, value), inputs, seed)| {
                    let (_, pullback) = differentiate_at((query, key, value))
                        .with_captures(inputs)
                        .vjp(|(query, key, value), inputs| {
                            let mask = match capacity {
                                Some(count) => AttentionMask::prefix(inputs.positions(), inputs.valid(), count)?,
                                None => AttentionMask::packed(&inputs, None)?,
                            };
                            mask.attend(&query, &key, &value, 1.0, None, DEFAULT_ATTENTION_SCORE_BUDGET, None)
                        })
                        .unwrap();
                    let saved = pullback
                        .residuals()
                        .iter()
                        .map(|residual| residual.r#type().element_count().unwrap().unwrap())
                        .sum::<usize>();
                    let limit = length * (32 * 8 + 2) + count * (2 * 8 + 2);
                    assert!(saved <= limit, "retained {saved} elements");
                    Ok(pullback.apply_materialized(seed).unwrap())
                },
                ((query.clone(), key.clone(), key), inputs, query),
            )
            .unwrap();
            program.instructions().len()
        };
        // The default budget holds the scores of `direct` keys for 32 query heads. The first pair of lengths stays
        // direct and the second pair scans key blocks, whatever the key block size.
        let direct = DEFAULT_ATTENTION_SCORE_BUDGET / (size_of::<f32>() * 32 * QUERY_BLOCK_SIZE);
        trace(QUERY_BLOCK_SIZE, Some(4 * KEY_BLOCK_SIZE));
        assert_eq!(trace(direct / 4, None), trace(direct, None));
        assert_eq!(trace(2 * direct, None), trace(8 * direct, None));
    }

    #[test]
    fn test_local_key_slice() {
        // The final full slice ends exactly at the last key. No clamping shifts the preceding history.
        assert_eq!(local_key_slice(1024, 1024, 1280), Some((0, 1152)));
        assert_eq!(local_key_slice(1025, 1024, 1280), Some((0, 1152)));
        assert_eq!(local_key_slice(1024, 1024, 1152), None);
        assert_eq!(local_key_slice(4, 4, 149), Some((-12, 144)));
    }

    #[test]
    fn test_use_key_blocks() {
        let budget = DEFAULT_ATTENTION_SCORE_BUDGET;
        let limit = budget / (size_of::<f32>() * 32 * QUERY_BLOCK_SIZE);
        assert!(!use_key_blocks(1, limit, 32, limit, budget));
        assert!(use_key_blocks(1, limit, 32, limit + 1, budget));
        assert!(use_key_blocks(1, limit, 32, limit, budget - 1));
        assert!(use_key_blocks(2, limit, 32, limit, budget));
        assert!(!use_key_blocks(2, limit, 16, limit, budget));
        assert!(!use_key_blocks(16, 1, 32, 32_768, budget));
        assert!(use_key_blocks(1 << (usize::BITS - 1), 1, 2, KEY_BLOCK_SIZE + 1, usize::MAX));
        assert!(!use_key_blocks(1, 1, 1, KEY_BLOCK_SIZE, 0));
    }

    #[test]
    fn test_first_key_block() {
        // The first query lies on a key block boundary. Only the second row can see the preceding block.
        let index = Array::scalar((2 * KEY_BLOCK_SIZE / QUERY_BLOCK_SIZE) as i64).unwrap();
        let positions = Array::matrix(3, 2, vec![0i32, 1, 1, 2, -1, -1]).unwrap();
        assert_eq!(first_key_block(&index, &positions).unwrap(), Array::scalar(1i64).unwrap());

        let positions = Array::matrix(2, 2, vec![0i32, 1, -1, -1]).unwrap();
        assert_eq!(first_key_block(&index, &positions).unwrap(), Array::scalar(2i64).unwrap());
    }
}
