//! Tile pipelines in a traced kernel. Each [stream](TileStream) supplies one tile per step.
//! A group prefetches into private slots and waits for each group of tiles in order before reusing its slots.
//! [Chained phases](KernelContextExtension::tile_pipeline_phases) share slots and let the consumer release each input.
//!
//! [Unrolled pipelines](KernelContextExtension::tile_pipeline_group) select rows, chunks, blocks or runtime tiles.
//! [Windowed loops](KernelContextExtension::tile_pipeline_group_loop) select rows by a traced index and drain all
//! pending copies before the next window starts. [Mapped pipelines](KernelContextExtension::tile_pipeline_map)
//! can keep results alive across steps even after their input slots have been reused.

use std::array;
use std::collections::VecDeque;

use ryft_core::{
    Array, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayReferenceTransform, ArrayReferenceTransformIndex,
    ArrayType, NestedTracingContext, ProgramError, ReferenceAccessMode, ReferenceRead, ReferenceReadOperation,
    ReferenceTransform, ReferenceView, StagingContext, Tracer, TypeError, Typed, Value,
};

use crate::authoring::control_flow::{carry_signature, grouped_loop, step_index, validate_carries};
use crate::indexing::TileLoadOperation;
use crate::memory::{AsyncCopyOperation, ScratchOperation, WaitOperation};

use super::{
    KernelContextExtension, KernelReferenceTarget, StaticReference, bind_scratch, charge_unrolled_iterations,
    validate_kernel_tracer, validate_tile_indices, validate_tile_shape,
};

/// One read-only stream in a coordinated tile pipeline. Each stream can have its own element type, rank and tile shape.
/// All streams in a group must yield the same number of tiles.
pub struct TileStream<'a, V: Value<Type = ArrayIrType>> {
    /// An input or a static view of one. The context resolves the view before issuing any copies.
    source: &'a dyn KernelReferenceTarget<V>,

    /// The selection applies to the view, after any transforms on the source.
    selection: TileSelection<'a, V>,

    /// Number of additional consumer steps before another copy can overwrite the slot.
    release_delay: usize,
}

impl<'a, V: Value<Type = ArrayIrType>> TileStream<'a, V> {
    /// Selects one tile per leading index. A source of shape `[K, M, N]` yields `K` tiles of shape `[M, N]`.
    #[inline]
    pub fn rows(source: &'a impl KernelReferenceTarget<V>) -> Self {
        Self { source, selection: TileSelection::Rows, release_delay: 0 }
    }

    /// Splits `axis` into complete chunks of `width` elements without dropping the axis. For example, splitting
    /// shape `[M, K]` along axis one yields `K / width` tiles of shape `[M, width]`. Staging checks the axis and
    /// rejects zero widths and partial chunks.
    #[inline]
    pub fn chunks(source: &'a impl KernelReferenceTarget<V>, axis: usize, width: usize) -> Self {
        Self { source, selection: TileSelection::Chunks { axis, width }, release_delay: 0 }
    }

    /// Reads complete blocks in the order given by `indices`. Each index is a block coordinate relative to the source
    /// view. For example, with shape `[2, 4]`, index `[1, 2]` reads rows `2..4` and columns `8..12`. A stream may skip
    /// or repeat blocks, so different inputs can follow different paths through a matrix.
    ///
    /// The shape must have one positive extent per axis. Staging checks all coordinates before the first copy.
    /// The number of indices is the step count. Use [`Self::chunks`] to traverse just one axis in order.
    #[inline]
    pub fn blocks<const N: usize>(
        source: &'a impl KernelReferenceTarget<V>,
        shape: &'a [usize; N],
        indices: &'a [[usize; N]],
    ) -> Self {
        let selection = TileSelection::Blocks { shape, indices: indices.as_flattened() };
        Self { source, selection, release_delay: 0 }
    }

    /// Selects one tile per step using runtime coordinates along the first `N` axes. For example, if the source has
    /// shape `[R, C, M, K]`, the coordinates `[[r, c], [r, d]]` select two `[M, K]` tiles. The number of steps is known
    /// when tracing. Each coordinate can read a page table or use a grid coordinate converted to a scalar integer
    /// array.
    ///
    /// Supply at least one coordinate per step. Each indexed axis must be non-empty. As with [dynamic
    /// indexing](ReferenceView::dynamic_index), negative scalar integer indices count from the end once. Each
    /// coordinate then clamps to the axis bounds. Use [blocks](Self::blocks) or [dynamic blocks](Self::dynamic_blocks)
    /// for ranges that keep the source rank.
    #[inline]
    pub fn indexed<const N: usize>(source: &'a impl KernelReferenceTarget<V>, indices: &'a [[V; N]]) -> Self {
        let selection = TileSelection::Indexed { axes: N, indices: indices.as_flattened() };
        Self { source, selection, release_delay: 0 }
    }

    /// Keeps each input slot for `steps` more consumer calls before refilling it. By default, the pipeline can reuse a
    /// slot as soon as its consumer returns. With three stages and a delay of one, the copy for step three starts after
    /// step one consumes its inputs. Another stream with no delay can issue that same step's copy after step zero. The
    /// delay must be less than the number of stages.
    ///
    /// Every window drains before advancing. The delay controls refills within a window and does not extend the
    /// lifetime of a slot into the next window.
    #[inline]
    pub fn with_release_delay(mut self, steps: usize) -> Self {
        self.release_delay = steps;
        self
    }

    /// Returns whether each slot owns a scratch buffer, which every selection except runtime blocks needs.
    fn uses_scratch(&self) -> bool {
        !matches!(self.selection, TileSelection::DynamicBlocks { .. })
    }
}

impl<'o, C> TileStream<'o, Tracer<C>>
where
    C: StagingContext<Type = ArrayIrType, Constant = ArrayIrValue<Array>>,
    C::Operation: From<ArrayIrOperation<Array>> + From<TileLoadOperation>,
{
    /// Selects blocks at runtime, preserving the rank of the source view. With a tile shape of `[2, 4]` and block index
    /// `[r, c]`, the tile starts at element `[2 * r, 4 * c]`. Each coordinate must be a dimension or a non-negative
    /// integer scalar. The shape must have one positive extent per axis.
    ///
    /// This stream issues a [tile load](KernelContextExtension::tile_load) at each prefetch and keeps the resulting
    /// array until the consumer runs. Elements outside the source view are zero. Other streams can issue asynchronous
    /// copies in the same pipeline. Use [indexed](Self::indexed) for an asynchronous copy from a matrix that already
    /// has separate tile axes.
    pub fn dynamic_blocks<const N: usize>(
        source: &'o impl KernelReferenceTarget<Tracer<C>>,
        shape: &'o [usize; N],
        indices: &'o [[Tracer<C>; N]],
    ) -> Self {
        // Only this selection needs tile loads. Keep their operation bounds off ordinary copy pipelines.
        let selection = TileSelection::DynamicBlocks {
            shape,
            indices: indices.as_flattened(),
            load: |source, shape, indices| source.root().context().tile_load(source, shape, indices, Some(0u8)),
        };
        Self { source, selection, release_delay: 0 }
    }
}

/// One step of a [chain of tile pipelines](KernelContextExtension::tile_pipeline_phases). Each input has a private
/// slot. [Wait](Self::wait) for its tile, then [release](Self::release) the slot when the next prefetch can start.
/// The callback can interleave these actions for different inputs.
pub struct TileStep<'o, V> {
    /// Only the current step can wait for or release these slots.
    slots: &'o mut [TileSlot<V>],

    /// Issues the next prefetch for this slot, if there is one.
    refill: &'o mut dyn FnMut(usize, Option<&V>) -> Result<Option<V>, ProgramError>,
}

impl<C> TileStep<'_, Tracer<C>>
where
    C: StagingContext<Type = ArrayIrType>,
    C::Operation: From<WaitOperation> + From<ReferenceReadOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>>,
{
    /// Waits for input `stream` and returns an immutable snapshot. A [dynamic block](TileStream::dynamic_blocks) is
    /// already an array and needs no copy wait.
    ///
    /// # Errors
    ///
    /// Rejects an unknown stream or a second wait for the same input. Propagates wait and read errors.
    pub fn wait(&mut self, stream: usize) -> Result<Tracer<C>, ProgramError> {
        let slot = self.slots.get_mut(stream).ok_or_else(|| TypeError::invalid("unknown tile pipeline stream"))?;
        if slot.released || slot.pending.is_none() {
            return Err(TypeError::invalid("tile pipeline inputs can be awaited only once per step").into());
        }
        slot.wait()?;
        slot.read()
    }

    /// Releases the slot of input `stream` and immediately issues its next prefetch, even across a phase boundary.
    /// The snapshot returned by [wait](Self::wait) remains valid.
    ///
    /// # Errors
    ///
    /// Requires exactly one preceding wait for this input in the current step. Propagates prefetch errors.
    pub fn release(&mut self, stream: usize) -> Result<(), ProgramError> {
        let slot = self.slots.get_mut(stream).ok_or_else(|| TypeError::invalid("unknown tile pipeline stream"))?;
        if slot.released || slot.pending.is_some() {
            return Err(TypeError::invalid("each tile pipeline release requires a preceding wait").into());
        }
        slot.pending = (self.refill)(stream, slot.scratch.as_ref())?;
        slot.released = true;
        Ok(())
    }

    /// Preserve the group ordering. Every copy completes before the first snapshot.
    pub(super) fn wait_all<const N: usize>(&mut self) -> Result<[Tracer<C>; N], ProgramError> {
        for slot in &*self.slots {
            slot.wait()?;
        }
        let values = self.slots.iter_mut().map(TileSlot::read).collect::<Result<Vec<_>, _>>()?;
        Ok(values.try_into().unwrap_or_else(|_| unreachable!()))
    }
}

/// How the step selects one tile. Only rows and runtime indices drop axes.
enum TileSelection<'a, V: Value<Type = ArrayIrType>> {
    /// One tile per index of the leading axis, which the tile drops. See [`TileStream::rows`].
    Rows,

    /// Consecutive complete chunks of one axis, which the tile keeps. See [`TileStream::chunks`].
    Chunks {
        /// Axis of the source view to split.
        axis: usize,

        /// Number of elements of `axis` in each tile.
        width: usize,
    },

    /// Complete blocks at coordinates known while tracing. See [`TileStream::blocks`].
    Blocks {
        /// Extent of a block along each axis of the source view.
        shape: &'a [usize],

        /// Block coordinates of all steps in order, with `shape.len()` values per step.
        indices: &'a [usize],
    },

    /// One tile per step at runtime coordinates along the leading axes, which the tile drops.
    /// See [`TileStream::indexed`].
    Indexed {
        /// Number of leading axes that each step indexes.
        axes: usize,

        /// Coordinates of all steps in order, with `axes` values per step.
        indices: &'a [V],
    },

    /// Blocks at runtime coordinates, read with a tile load and not an asynchronous copy.
    /// See [`TileStream::dynamic_blocks`].
    DynamicBlocks {
        /// Extent of a block along each axis of the source view.
        shape: &'a [usize],

        /// Block coordinates of all steps in order, with `shape.len()` values per step.
        indices: &'a [V],

        /// Stages the tile load of one block from the view, the block shape and the coordinates of one step.
        /// Only [`TileStream::dynamic_blocks`] has the operation bounds that a tile load requires.
        load: fn(&ReferenceView<V, ArrayReferenceTransform, V>, &[usize], &[V]) -> Result<V, ProgramError>,
    },
}

/// An asynchronous stream holds a token until its scratch buffer is ready. A tile load instead holds its value.
struct TileSlot<V> {
    /// Private scratch buffer that copies of this input fill, or [`None`] for a
    /// [dynamic block](TileStream::dynamic_blocks).
    scratch: Option<V>,

    /// Token of the copy in flight, or the loaded array of a dynamic block. It is [`None`] from the read of the current
    /// step until the next prefetch.
    pending: Option<V>,

    /// Whether the consumer released this slot in the current step, so that its next prefetch has already been issued.
    released: bool,
}

impl<C> TileSlot<Tracer<C>>
where
    C: StagingContext<Type = ArrayIrType>,
    C::Operation: From<WaitOperation> + From<ReferenceReadOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>>,
{
    /// Waits for the pending copy. A runtime block is already an array.
    fn wait(&self) -> Result<(), ProgramError> {
        if let Some(scratch) = &self.scratch {
            scratch.context().wait(self.pending.as_ref().unwrap())?;
        }
        Ok(())
    }

    /// Takes the pending value and returns an immutable snapshot of the tile.
    fn read(&mut self) -> Result<Tracer<C>, ProgramError> {
        let pending = self.pending.take().unwrap();
        match &self.scratch {
            Some(scratch) => scratch.read(),
            None => Ok(pending),
        }
    }
}

/// All phases share the same scratch ring. Validate every input before allocating the first slot.
pub(super) fn tile_pipeline<C: StagingContext<Type = ArrayIrType>, const N: usize>(
    context: &C,
    phases: &[[TileStream<'_, C::Value>; N]],
    maximum_tiles: usize,
    stages: usize,
    mut consume: impl FnMut(usize, usize, &mut TileStep<'_, C::Value>) -> Result<(), ProgramError>,
) -> Result<(), ProgramError>
where
    C::Operation: From<ScratchOperation>
        + From<AsyncCopyOperation>
        + From<WaitOperation>
        + From<ReferenceReadOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>>,
{
    let Some(first) = phases.first() else {
        return Err(TypeError::invalid("kernel tile pipelines require at least one phase").into());
    };

    let mut views = Vec::with_capacity(phases.len());
    let mut ends = Vec::with_capacity(phases.len());
    let mut count = 0usize;
    let mut tiles = Vec::new();
    for sources in phases {
        let (references, shapes, length) = pipeline_sources(context, sources, maximum_tiles, stages)?;

        if !tiles.is_empty() && shapes != tiles {
            return Err(TypeError::invalid("tile pipeline phases require matching tile types").into());
        }

        if sources.iter().zip(first).any(|(source, initial)| source.uses_scratch() != initial.uses_scratch()) {
            return Err(TypeError::invalid("tile pipeline phases require matching input storage").into());
        }

        tiles = shapes;
        count = count.checked_add(length).filter(|&total| total <= maximum_tiles).ok_or_else(|| {
            TypeError::invalid(format!("kernel tile pipeline phases exceed the bound of {maximum_tiles} tiles"))
        })?;
        ends.push(count);
        views.push(references.into_iter().map(StaticReference::into_view).collect::<Result<Vec<_>, _>>()?);
    }

    charge_unrolled_iterations(count)?;
    let streams = array::from_fn::<_, N, _>(|stream| {
        let source = &first[stream];
        (source.uses_scratch().then_some(&tiles[stream]), source.release_delay)
    });

    pipeline_window(
        context,
        streams,
        count,
        stages,
        |step| {
            let phase = ends.partition_point(|&end| end <= step);
            let index = if phase == 0 { step } else { step - ends[phase - 1] };
            Ok((phase, index))
        },
        |&(phase, index), stream, slot| {
            let view = &views[phase][stream];
            let source = match phases[phase][stream].selection {
                TileSelection::Rows => view.clone().index(0, index)?,
                TileSelection::Chunks { axis, width } => {
                    let mut ranges = vec![None; tiles[stream].rank()];
                    ranges[axis] = Some(index * width..(index + 1) * width);
                    view.slice_ranges(&ranges)?
                }
                TileSelection::Blocks { shape, indices } => {
                    let start = index * shape.len();
                    let ranges = shape
                        .iter()
                        .zip(&indices[start..])
                        .map(|(&width, &block)| Some(block * width..(block + 1) * width))
                        .collect::<Vec<_>>();
                    view.slice_ranges(&ranges)?
                }
                TileSelection::Indexed { axes, indices } => {
                    let mut source = view.clone();
                    for coordinate in &indices[index * axes..(index + 1) * axes] {
                        source = source.dynamic_index(0, coordinate)?;
                    }
                    source
                }
                TileSelection::DynamicBlocks { shape, indices, load } => {
                    let start = index * shape.len();
                    return load(view, shape, &indices[start..start + shape.len()]);
                }
            };
            context.async_copy(&source, slot.unwrap())
        },
        |(phase, index), step| consume(phase, index, step),
    )
}

/// Manual release determines the point of the refill. A delay would give the same slot two owners.
pub(super) fn tile_pipeline_phases<C: StagingContext<Type = ArrayIrType>, const N: usize>(
    context: &C,
    phases: &[[TileStream<'_, C::Value>; N]],
    maximum_tiles: usize,
    stages: usize,
    mut consume: impl FnMut(usize, usize, &mut TileStep<'_, C::Value>) -> Result<(), ProgramError>,
) -> Result<(), ProgramError>
where
    C::Operation: From<ScratchOperation>
        + From<AsyncCopyOperation>
        + From<WaitOperation>
        + From<ReferenceReadOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>>,
{
    if phases.iter().flatten().any(|stream| stream.release_delay != 0) {
        return Err(TypeError::invalid("manual tile pipeline releases cannot use a release delay").into());
    }

    tile_pipeline(context, phases, maximum_tiles, stages, |phase, index, step| {
        consume(phase, index, step)?;
        if step.slots.iter().any(|slot| !slot.released) {
            return Err(TypeError::invalid("each tile pipeline input must be released before the step ends").into());
        }

        Ok(())
    })
}

/// Keep each product alive until its turn to be consumed, independently of the input slots that produced it.
pub(super) fn tile_pipeline_map<C: StagingContext<Type = ArrayIrType>, const N: usize>(
    context: &C,
    sources: [TileStream<'_, C::Value>; N],
    maximum_tiles: usize,
    stages: usize,
    results: usize,
    mut produce: impl FnMut(usize, [C::Value; N]) -> Result<C::Value, ProgramError>,
    mut consume: impl FnMut(usize, C::Value) -> Result<(), ProgramError>,
) -> Result<(), ProgramError>
where
    C::Operation: From<ScratchOperation>
        + From<AsyncCopyOperation>
        + From<WaitOperation>
        + From<ReferenceReadOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>>,
{
    if results == 0 {
        return Err(TypeError::invalid("kernel tile pipelines require positive result capacity").into());
    }

    let mut pending = VecDeque::new();
    context.tile_pipeline_group(sources, maximum_tiles, stages, |index, tiles| {
        let value = produce(index, tiles)?;

        validate_kernel_tracer(context, &value)?;

        if !matches!(value.r#type().as_ref(), ArrayIrType::Array(_)) {
            return Err(TypeError::invalid("kernel pipeline producers must yield arrays").into());
        }
        pending.push_back((index, value));

        if pending.len() == results {
            let (index, value) = pending.pop_front().unwrap();
            consume(index, value)?;
        }

        Ok(())
    })?;

    for (index, value) in pending {
        consume(index, value)?;
    }

    Ok(())
}

/// A bounded loop carries only the user's state and the immutable source. The full-window loop and optional shorter
/// last window have different bodies. Each drains before leaving its own region.
pub(super) fn tile_pipeline_loop<C, F, const N: usize>(
    context: &C,
    sources: [TileStream<'_, C::Value>; N],
    maximum_tiles: usize,
    window: usize,
    stages: usize,
    mut inputs: Vec<C::Value>,
    mut consume: F,
) -> Result<Vec<C::Value>, ProgramError>
where
    C: StagingContext<Type = ArrayIrType, Constant = ArrayIrValue<Array>>,
    C::Operation: From<ArrayIrOperation<Array>>
        + From<ScratchOperation>
        + From<AsyncCopyOperation>
        + From<WaitOperation>
        + From<ReferenceReadOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>>,
    F: FnMut(
        Tracer<NestedTracingContext<C>>,
        [Tracer<NestedTracingContext<C>>; N],
        Vec<Tracer<NestedTracingContext<C>>>,
    ) -> Result<Vec<Tracer<NestedTracingContext<C>>>, ProgramError>,
{
    if window == 0 {
        return Err(TypeError::invalid("kernel tile pipelines require a positive window size").into());
    }

    if sources.iter().any(|stream| !matches!(stream.selection, TileSelection::Rows)) {
        return Err(TypeError::invalid("windowed kernel tile pipelines require leading tile axes").into());
    }

    let (references, tiles, count) = pipeline_sources(context, &sources, maximum_tiles, stages)?;

    for input in &inputs {
        validate_kernel_tracer(context, input)?;
    }

    if count == 0 {
        return Ok(inputs);
    }

    let carried = inputs.len();
    inputs.extend(references.iter().map(|reference| reference.root.clone()));
    let mut outputs = grouped_loop(context, count, window, inputs, |base, length, mut state| {
        let nested = base.context();
        let roots = state.split_off(carried);
        let signature = carry_signature(nested, &state)?;
        let mut views = Vec::with_capacity(N);
        for (root, reference) in roots.iter().zip(&references) {
            let mut source = ReferenceView::new(root.clone())?;
            for transform in &reference.transforms {
                source = source.with_bound_transform(transform.clone(), vec![])?;
            }
            views.push(source);
        }
        pipeline_window(
            nested,
            array::from_fn::<_, N, _>(|stream| (Some(&tiles[stream]), sources[stream].release_delay)),
            length,
            stages,
            |offset| step_index(&base, offset),
            |index, stream, slot| nested.async_copy(&views[stream].clone().dynamic_index(0, index)?, slot.unwrap()),
            |index, step| {
                state = consume(index, step.wait_all()?, std::mem::take(&mut state))?;
                validate_carries(nested, &state, &signature, "kernel tile pipeline")
            },
        )?;
        state.extend(roots);
        Ok(state)
    })?;

    outputs.truncate(carried);

    Ok(outputs)
}

/// Resolve all streams before allocating scratch. The number of staged iterations counts groups, independent of
/// the number of copies issued at each step.
fn pipeline_sources<'a, C: StagingContext<Type = ArrayIrType>, const N: usize>(
    context: &C,
    sources: &[TileStream<'a, C::Value>; N],
    maximum_tiles: usize,
    stages: usize,
) -> Result<(Vec<StaticReference<'a, C::Value>>, Vec<ArrayType>, usize), ProgramError> {
    if stages == 0 {
        return Err(TypeError::invalid("kernel tile pipelines require a positive stage count").into());
    }

    let mut references = Vec::with_capacity(N);
    let mut tiles = Vec::with_capacity(N);
    let mut count = None;
    for stream in sources {
        if stream.release_delay >= stages {
            return Err(TypeError::invalid("kernel tile release delay must be less than the stage count").into());
        }

        let reference = StaticReference::new(stream.source, ReferenceAccessMode::Read)?;

        validate_kernel_tracer(context, reference.root)?;

        if !reference.bindings.is_empty() {
            return Err(TypeError::invalid("kernel tile pipelines require a static source view").into());
        }

        validate_tile_shape(&reference.referent)?;

        let mut shape = reference.dimensions.clone();
        let mut blocks = |block: &[usize], indices: usize| -> Result<usize, ProgramError> {
            if block.is_empty() || block.len() != shape.len() || block.contains(&0) {
                return Err(TypeError::invalid("expected one positive block size per source axis").into());
            }

            shape.copy_from_slice(block);
            Ok(indices / block.len())
        };

        let length = match stream.selection {
            TileSelection::Rows => {
                if shape.is_empty() {
                    return Err(TypeError::invalid("kernel tile pipelines require a leading tile axis").into());
                }
                shape.remove(0)
            }
            TileSelection::Chunks { axis, width } => {
                let extent =
                    shape.get_mut(axis).ok_or_else(|| TypeError::invalid("invalid kernel tile pipeline axis"))?;
                if width == 0 || !extent.is_multiple_of(width) {
                    return Err(
                        TypeError::invalid("kernel tile pipelines require complete positive-width chunks").into()
                    );
                }

                let length = *extent / width;
                *extent = width;
                length
            }
            TileSelection::Blocks { shape, indices } => blocks(shape, indices.len())?,
            TileSelection::Indexed { axes, indices } => {
                if axes == 0 || axes > shape.len() || shape[..axes].contains(&0) {
                    return Err(TypeError::invalid("runtime tile indices require non-empty leading axes").into());
                }

                shape.drain(..axes);
                indices.len() / axes
            }
            TileSelection::DynamicBlocks { shape, indices, .. } => blocks(shape, indices.len())?,
        };

        if length > maximum_tiles {
            return Err(TypeError::invalid(format!(
                "kernel tile pipeline requires {length} tiles but its bound is {maximum_tiles}",
            ))
            .into());
        }

        if count.replace(length).is_some_and(|previous| previous != length) {
            return Err(TypeError::invalid("kernel tile pipeline streams require equal tile counts").into());
        }

        let tile = ArrayType::new_static(reference.referent.data_type(), shape);
        if let TileSelection::Blocks { shape: block, indices } = stream.selection {
            // Compare with the quotient first. Multiplying an unchecked index by its width can overflow.
            for (step, index) in indices.chunks_exact(block.len()).enumerate() {
                for (axis, &position) in index.iter().enumerate() {
                    if position >= reference.dimensions[axis] / block[axis] {
                        return Err(TypeError::invalid(format!(
                            "kernel tile pipeline block {position} exceeds axis {axis} at step {step}",
                        ))
                        .into());
                    }
                }
            }
        } else if let TileSelection::Indexed { indices, .. } = stream.selection {
            let transform = ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic };
            for index in indices {
                validate_kernel_tracer(context, index)?;
                transform.validate_bindings(&reference.referent, &[index.r#type().as_ref()])?;
            }
        } else if let TileSelection::DynamicBlocks { shape: block, indices, .. } = stream.selection {
            validate_tile_shape(&tile)?;

            for index in indices {
                validate_kernel_tracer(context, index)?;
            }

            for coordinates in indices.chunks_exact(block.len()) {
                validate_tile_indices(&reference.dimensions, block, coordinates)?;
            }
        }

        tiles.push(tile);
        references.push(reference);
    }

    let count = count.ok_or_else(|| TypeError::invalid("kernel tile pipelines require at least one source"))?;

    Ok((references, tiles, count))
}

/// Fill a ring of scratch slots and consume each step in order. The first copy for a step computes its position.
/// Streams that release later share that position but have their own pending tokens.
fn pipeline_window<C: StagingContext<Type = ArrayIrType>, I, const N: usize>(
    context: &C,
    streams: [(Option<&ArrayType>, usize); N],
    count: usize,
    stages: usize,
    mut position: impl FnMut(usize) -> Result<I, ProgramError>,
    mut issue: impl FnMut(&I, usize, Option<&C::Value>) -> Result<C::Value, ProgramError>,
    mut consume: impl FnMut(I, &mut TileStep<'_, C::Value>) -> Result<(), ProgramError>,
) -> Result<(), ProgramError>
where
    C::Operation: From<ScratchOperation>
        + From<WaitOperation>
        + From<ReferenceReadOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>>,
{
    let depth = stages.min(count);
    let mut slots = (0..depth)
        .map(|_| {
            streams
                .iter()
                .map(|(tile, _)| {
                    let scratch = tile.map(|tile| bind_scratch(context, tile.clone(), 16)).transpose()?;
                    Ok(TileSlot { scratch, pending: None, released: false })
                })
                .collect::<Result<Vec<_>, ProgramError>>()
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut positions = (0..depth).map(|_| None).collect::<Vec<_>>();

    for turn in 0..depth + count {
        let slot = turn % depth;
        let current = (turn >= depth).then(|| positions[slot].take().unwrap());
        let mut prefetch = |step: usize, stream: usize, scratch: Option<&C::Value>| {
            if step >= count {
                return Ok(None);
            }

            let next = &mut positions[step % depth];
            if next.is_none() {
                *next = Some(position(step)?);
            }
            issue(next.as_ref().unwrap(), stream, scratch).map(Some)
        };

        if let Some(index) = current {
            let mut refill = |stream, scratch: Option<&C::Value>| prefetch(turn, stream, scratch);
            consume(index, &mut TileStep { slots: &mut slots[slot], refill: &mut refill })?;
        }

        // Fill the first `depth` slots together. After consuming step i, a stream with delay d can refill the slot from
        // step i - d. An explicit release already issued its next prefetch in the callback.
        for (stream, &(_, delay)) in streams.iter().enumerate() {
            let step = if turn < depth {
                turn
            } else if turn - depth >= delay {
                turn - delay
            } else {
                continue;
            };

            if step >= count {
                continue;
            }

            let input = &mut slots[step % depth][stream];
            if !std::mem::take(&mut input.released) {
                input.pending = prefetch(step, stream, input.scratch.as_ref())?;
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{DataType, ReferenceType, ReferenceWrite};

    use crate::authoring::tests::{TestContext, copy_call};
    use crate::authoring::{kernel_unroll_iteration, with_kernel_unroll_budget};
    use crate::calls::{KernelCallOperation, KernelDefinition, KernelParameter};
    use crate::grids::Grid;
    use crate::initialization::KernelInitializationError;
    use crate::operations::KernelOperation;
    use crate::validation::KernelParameterAccess;

    use super::*;

    #[test]
    fn test_tile_stream_rows() {
        let context = TestContext::new();
        let source = context.input(ReferenceType::new(ArrayType::new_static(DataType::F32, [3, 2, 4])).into());
        let (_, tiles, count) = pipeline_sources(&context, &[TileStream::rows(&source)], 3, 1).unwrap();

        assert_eq!(count, 3);
        assert_eq!(tiles, [ArrayType::new_static(DataType::F32, [2, 4])]);
    }

    #[test]
    fn test_tile_stream_chunks() {
        let context = TestContext::new();
        let source = context.input(ReferenceType::new(ArrayType::new_static(DataType::I32, [3, 8])).into());
        let (_, tiles, count) = pipeline_sources(&context, &[TileStream::chunks(&source, 1, 2)], 4, 1).unwrap();

        assert_eq!(count, 4);
        assert_eq!(tiles, [ArrayType::new_static(DataType::I32, [3, 2])]);
    }

    #[test]
    fn test_tile_stream_blocks() {
        let source = ArrayType::new_static(DataType::U8, [4, 6]);
        let output = ArrayType::new_static(DataType::U8, [3, 2, 2]);
        let input = KernelParameter::whole_array(source.clone(), KernelParameterAccess::ReadOnly).unwrap();
        let destination = KernelParameter::whole_array(output.clone(), KernelParameterAccess::WriteOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![input, destination]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let stream = TileStream::blocks(&references[0], &[2, 2], &[[1, 2], [0, 1], [1, 2]]);
            let output = ReferenceView::new(references[1].clone())?;
            references[0]
                .context()
                .tile_pipeline_group([stream], 3, 2, |index, [tile]| output.clone().index(0, index)?.write(&tile))
        })
        .unwrap();

        let input = Array::new(source, (0..24).collect()).unwrap();
        let expected = Array::new(output, vec![16, 17, 22, 23, 2, 3, 8, 9, 16, 17, 22, 23]).unwrap();
        assert_eq!(definition.interpret(vec![input], 1), Ok(vec![expected]));
    }

    #[test]
    fn test_tile_stream_blocks_invalid() {
        let context = TestContext::new();
        let source = context.input(ReferenceType::new(ArrayType::new_static(DataType::F32, [3, 8])).into());
        for (stream, message) in [
            (TileStream::blocks(&source, &[1], &[[0]]), "expected one positive block size per source axis"),
            (TileStream::blocks(&source, &[0, 2], &[[0, 0]]), "expected one positive block size per source axis"),
            (
                TileStream::blocks(&source, &[2, 4], &[[0, 0], [1, 1]]),
                "kernel tile pipeline block 1 exceeds axis 0 at step 1",
            ),
        ] {
            let result = context.tile_pipeline_group([stream], 2, 1, |_, _| unreachable!());
            assert_eq!(result, Err(ProgramError::Type(TypeError::invalid(message))));
        }
        assert!(context.builder().borrow().instructions().is_empty());
    }

    #[test]
    fn test_tile_stream_indexed() {
        let tiles = ArrayType::new_static(DataType::I32, [2, 3, 2]);
        let output = ArrayType::new_static(DataType::I32, [2, 2]);
        let input = KernelParameter::whole_array(tiles.clone(), KernelParameterAccess::ReadOnly).unwrap();
        let index =
            KernelParameter::whole_array(ArrayType::scalar(DataType::I64), KernelParameterAccess::ReadOnly).unwrap();
        let result = KernelParameter::whole_array(output, KernelParameterAccess::WriteOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![input, index.clone(), index, result]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let row = references[1].read()?;
            let column = references[2].read()?;
            let indices = [[row.clone(), column.clone()], [column, row]];
            let stream = TileStream::indexed(&references[0], &indices);
            let output = ReferenceView::new(references[3].clone())?;
            references[0]
                .context()
                .tile_pipeline_group([stream], 2, 1, |index, [tile]| output.clone().index(0, index)?.write(&tile))
        })
        .unwrap();

        // Negative coordinates count from the end of their own axis. Values beyond either end clamp.
        let tiles = Array::from_elements(tiles, &(0..12i32).collect::<Vec<_>>()).unwrap();
        let inputs = vec![tiles.clone(), Array::scalar(-1i64).unwrap(), Array::scalar(0i64).unwrap()];
        let expected = Array::matrix(2, 2, vec![6i32, 7, 4, 5]).unwrap();
        assert_eq!(definition.interpret(inputs, 1), Ok(vec![expected]));

        let inputs = vec![tiles, Array::scalar(i64::MIN).unwrap(), Array::scalar(i64::MAX).unwrap()];
        let expected = Array::matrix(2, 2, vec![4i32, 5, 6, 7]).unwrap();
        assert_eq!(definition.interpret(inputs, 1), Ok(vec![expected]));
    }

    #[test]
    fn test_tile_stream_indexed_invalid() {
        let context = TestContext::new();
        let source = context.input(ReferenceType::new(ArrayType::new_static(DataType::I32, [3, 2])).into());
        let empty = context.input(ReferenceType::new(ArrayType::new_static(DataType::I32, [0, 2])).into());
        let index = context.input(ArrayType::scalar(DataType::I32).into());
        let invalid = context.input(ArrayType::scalar(DataType::F32).into());
        let foreign = TestContext::new().input(ArrayType::scalar(DataType::I32).into());
        let coordinates = [[index.clone()], [index.clone()]];
        assert_eq!(
            context.tile_pipeline_group([TileStream::indexed(&source, &coordinates)], 1, 1, |_, _| unreachable!()),
            Err(ProgramError::Type(TypeError::invalid("kernel tile pipeline requires 2 tiles but its bound is 1"))),
        );
        assert_eq!(
            context.tile_pipeline_group(
                [TileStream::indexed(&source, &[[index.clone()], [invalid]])],
                2,
                1,
                |_, _| unreachable!()
            ),
            Err(ProgramError::Type(TypeError::invalid(
                "reference transform requires a scalar integer index but received `f32[]`",
            ))),
        );
        assert_eq!(
            context.tile_pipeline_group([TileStream::indexed(&empty, &[[index]])], 2, 1, |_, _| unreachable!()),
            Err(ProgramError::Type(TypeError::invalid("runtime tile indices require non-empty leading axes"))),
        );
        assert_eq!(
            context.tile_pipeline_group([TileStream::indexed(&source, &[[foreign]])], 2, 1, |_, _| unreachable!()),
            Err(ProgramError::MismatchedProgramBuilders),
        );
        assert!(context.builder().borrow().instructions().is_empty());
    }

    #[test]
    fn test_tile_stream_with_release_delay() {
        let vector = ArrayType::new_static(DataType::I32, [3]);
        let state = KernelParameter::whole_array(vector, KernelParameterAccess::ReadWrite).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![state.clone(), state]).unwrap();
        let update = |destination: usize| -> KernelDefinition {
            KernelDefinition::trace(call.clone(), |(references, _)| {
                let early = TileStream::rows(&references[0]);
                let late = TileStream::rows(&references[1]).with_release_delay(1);
                let output = ReferenceView::new(references[destination].clone())?;
                references[0].context().tile_pipeline_group([early, late], 3, 2, |step, [a, b]| {
                    if step == 1 {
                        output.clone().index(0, 2)?.write(&a)?;
                    } else if step == 2 {
                        output.clone().index(0, 0)?.write(&b)?;
                    }
                    Ok(())
                })
            })
            .unwrap()
        };

        // At step one only the first stream has issued its third copy. The delayed stream can still change the input
        // for that step, and the consumer of the third tile must observe the replacement.
        let early = Array::vector(vec![3i32, 5, 7]).unwrap();
        let late = Array::vector(vec![11i32, 13, 17]).unwrap();
        let expected = Array::vector(vec![5i32, 13, 5]).unwrap();
        assert_eq!(update(1).interpret(vec![early.clone(), late], 1), Ok(vec![early, expected]));
        assert!(matches!(update(0).verify(), Err(KernelInitializationError::PendingCopyAccess { .. })));
    }

    #[test]
    fn test_tile_stream_dynamic_blocks() {
        let matrix = ArrayType::new_static(DataType::I32, [3, 5]);
        let tiles = ArrayType::new_static(DataType::I32, [2, 2, 3]);
        let source = KernelParameter::whole_array(matrix.clone(), KernelParameterAccess::ReadOnly).unwrap();
        let index =
            KernelParameter::whole_array(ArrayType::scalar(DataType::U32), KernelParameterAccess::ReadOnly).unwrap();
        let output = KernelParameter::whole_array(tiles.clone(), KernelParameterAccess::WriteOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![source, index, output]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let zero = context.scalar::<u32>(0)?;
            let index = references[1].read()?;
            let positions = [[zero.clone(), index.clone()], [index, zero]];
            let input = TileStream::dynamic_blocks(&references[0], &[2, 3], &positions);
            let output = ReferenceView::new(references[2].clone())?;
            context.tile_pipeline_group([input], 2, 1, |index, [tile]| output.clone().index(0, index)?.write(&tile))
        })
        .unwrap();

        // The first tile crosses the right boundary and the second crosses the bottom boundary.
        let matrix = Array::from_fn_elements(matrix, |i| Ok(i as i32)).unwrap();
        let inputs = vec![matrix.clone(), Array::scalar(1u32).unwrap()];
        let expected = Array::from_elements(tiles.clone(), &[3i32, 4, 0, 8, 9, 0, 10, 11, 12, 0, 0, 0]).unwrap();
        assert_eq!(definition.interpret(inputs, 1), Ok(vec![expected]));

        let inputs = vec![matrix, Array::scalar(u32::MAX).unwrap()];
        assert_eq!(definition.interpret(inputs, 1), Ok(vec![Array::from_elements(tiles, &[0i32; 12]).unwrap()]));
    }

    #[test]
    fn test_tile_stream_dynamic_blocks_invalid() {
        let context = TestContext::new();
        let source = context.input(ReferenceType::new(ArrayType::new_static(DataType::F32, [8])).into());
        let index = context.input(ArrayType::scalar(DataType::U32).into());
        let invalid = context.input(ArrayType::scalar(DataType::F32).into());
        let foreign = TestContext::new().input(ArrayType::scalar(DataType::U32).into());
        for (input, error) in [
            (
                TileStream::dynamic_blocks(&source, &[0], &[[index.clone()]]),
                ProgramError::Type(TypeError::invalid("expected one positive block size per source axis")),
            ),
            (
                TileStream::dynamic_blocks(&source, &[2], &[[index], [invalid]]),
                ProgramError::Type(TypeError::invalid("kernel tile index must be a dimension or integer scalar array")),
            ),
            (TileStream::dynamic_blocks(&source, &[2], &[[foreign]]), ProgramError::MismatchedProgramBuilders),
        ] {
            assert_eq!(context.tile_pipeline_group([input], 2, 1, |_, _| unreachable!()), Err(error));
        }
        assert!(context.builder().borrow().instructions().is_empty());
    }

    #[test]
    fn test_tile_step_wait() {
        let context = TestContext::new();
        let input = context.input(ReferenceType::new(ArrayType::new_static(DataType::I32, [2])).into());
        with_kernel_unroll_budget(|| {
            context.tile_pipeline_phases(&[[TileStream::rows(&input)]], 2, 1, |_, _, step| {
                assert!(matches!(
                    step.wait(1),
                    Err(ProgramError::Type(error)) if error == TypeError::invalid("unknown tile pipeline stream"),
                ));
                step.wait(0)?;
                step.release(0)?;

                // An early refill must not make a later step's token visible to this callback.
                assert!(matches!(
                    step.wait(0),
                    Err(ProgramError::Type(error))
                        if error == TypeError::invalid("tile pipeline inputs can be awaited only once per step"),
                ));
                Ok(())
            })
        })
        .unwrap();
    }

    #[test]
    fn test_tile_step_release() {
        let context = TestContext::new();
        let input = context.input(ReferenceType::new(ArrayType::new_static(DataType::I32, [1])).into());
        let error = ProgramError::Type(TypeError::invalid("each tile pipeline release requires a preceding wait"));
        with_kernel_unroll_budget(|| {
            context.tile_pipeline_phases(&[[TileStream::rows(&input)]], 1, 1, |_, _, step| {
                assert_eq!(step.release(0), Err(error.clone()));
                step.wait(0)?;
                step.release(0)?;
                assert_eq!(step.release(0), Err(error.clone()));
                Ok(())
            })
        })
        .unwrap();
    }

    #[test]
    fn test_tile_pipeline() {
        // The third copy reuses the first slot only after its read and the consumer's write.
        let operation = copy_call(ArrayType::new_static(DataType::I32, [3]));
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let output = ReferenceView::new(references[1].clone())?;
            references[0]
                .context()
                .tile_pipeline(&references[0], 3, None, |index, tile| output.clone().index(0, index)?.write(&tile))
        })
        .unwrap();

        assert_eq!(
            definition.body().to_string(),
            indoc! {"
                lambda %0:ref<i32[3]>, %1:ref<i32[3]> .
                let %2:ref<i32[]> = scratch [alignment=16]
                    %3:ref<i32[]> = scratch [alignment=16]
                    %4:ref<token[]> = async_copy [source_transforms=[index(axis=0, index=0)]] %0 %2
                    %5:ref<token[]> = async_copy [source_transforms=[index(axis=0, index=1)]] %0 %3
                    () = wait %4
                    %6:i32[] = reference_read %2
                    () = reference_write [transforms=[index(axis=0, index=0)]] %1 %6
                    %7:ref<token[]> = async_copy [source_transforms=[index(axis=0, index=2)]] %0 %2
                    () = wait %5
                    %8:i32[] = reference_read %3
                    () = reference_write [transforms=[index(axis=0, index=1)]] %1 %8
                    () = wait %7
                    %9:i32[] = reference_read %2
                    () = reference_write [transforms=[index(axis=0, index=2)]] %1 %9
                in ()"
            },
        );

        let input = Array::vector(vec![13i32, 17, 23]).unwrap();
        assert_eq!(definition.interpret(vec![input.clone()], 1), Ok(vec![input]));
    }

    #[test]
    fn test_tile_pipeline_validation() {
        let context = TestContext::new();
        let input =
            |shape: &[usize]| context.input(ReferenceType::new(ArrayType::new_static(DataType::I32, shape)).into());
        let scalar = input(&[]);
        let rows = input(&[2, 3]);
        let index = context.input(ArrayType::scalar(DataType::I32).into());
        let selected = ReferenceView::new(rows.clone()).unwrap().dynamic_index(0, &index).unwrap();
        let consume = |_, _| panic!("invalid or empty pipeline reached the consumer");
        with_kernel_unroll_budget(|| {
            assert_eq!(
                context.tile_pipeline(&scalar, 2, None, consume),
                Err(ProgramError::Type(TypeError::invalid("kernel tile pipelines require a leading tile axis"))),
            );
            assert_eq!(
                context.tile_pipeline(&selected, 3, None, consume),
                Err(ProgramError::Type(TypeError::invalid("kernel tile pipelines require a static source view"))),
            );

            context.tile_pipeline(&input(&[0, 3]), 0, None, consume).unwrap();
            assert_eq!(
                context.tile_pipeline(&rows, 2, Some(0), consume),
                Err(ProgramError::Type(TypeError::invalid("kernel tile pipelines require a positive stage count"))),
            );
            let delayed = TileStream::rows(&rows).with_release_delay(2);
            assert_eq!(
                context.tile_pipeline_group([delayed], 2, 2, |_, _| unreachable!()),
                Err(ProgramError::Type(TypeError::invalid(
                    "kernel tile release delay must be less than the stage count"
                ))),
            );

            for (axis, width, reason) in [
                (2, 1, "invalid kernel tile pipeline axis"),
                (0, 0, "kernel tile pipelines require complete positive-width chunks"),
                (1, 2, "kernel tile pipelines require complete positive-width chunks"),
                (1, 1, "kernel tile pipeline streams require equal tile counts"),
            ] {
                let streams = [TileStream::rows(&rows), TileStream::chunks(&rows, axis, width)];
                assert_eq!(
                    context.tile_pipeline_group(streams, 3, 2, |_, _| unreachable!()),
                    Err(ProgramError::Type(TypeError::invalid(reason))),
                );
            }
            assert_eq!(
                context.tile_pipeline_group([], 3, 2, |_, _| unreachable!()),
                Err(ProgramError::Type(TypeError::invalid("kernel tile pipelines require at least one source"))),
            );

            // One enclosing unrolled iteration leaves fewer than 1,024 slots. Fail before the first allocation.
            kernel_unroll_iteration().unwrap();
            assert_eq!(
                context.tile_pipeline(&input(&[1024]), 1024, None, consume),
                Err(ProgramError::Type(TypeError::invalid(
                    "kernel definition exceeds the limit of `1024` unrolled iterations",
                ))),
            );

            kernel_unroll_iteration().unwrap();
        });
        assert!(context.builder().borrow().instructions().is_empty());
    }

    #[test]
    fn test_tile_pipeline_pending_source() {
        // An explicit tracer can retain another view of a read-write source. The current row is available after its
        // wait. The next row still belongs to a pending copy, even when reached through a separate view.
        let vector = ArrayType::new_static(DataType::I32, [3]);
        let state = KernelParameter::whole_array(vector, KernelParameterAccess::ReadWrite).unwrap();
        let operation = KernelCallOperation::new(Grid::empty(), vec![state]).unwrap();
        let update = |offset: usize| -> KernelDefinition {
            KernelDefinition::trace(operation.clone(), |(references, _)| {
                let source = &references[0];
                let alias = ReferenceView::new(source.clone())?;
                source.context().tile_pipeline(source, 3, None, |index, tile| {
                    alias.clone().index(0, (index + offset) % 3)?.write(&tile)
                })
            })
            .unwrap()
        };

        let state = Array::vector(vec![11i32, 13, 17]).unwrap();
        assert_eq!(update(0).interpret(vec![state.clone()], 1), Ok(vec![state]));
        assert!(matches!(update(1).verify(), Err(KernelInitializationError::PendingCopyAccess { .. })));
    }

    #[test]
    fn test_tile_pipeline_phases() {
        let vector = ArrayType::new_static(DataType::I32, [4]);
        let state = KernelParameter::whole_array(vector.clone(), KernelParameterAccess::ReadWrite).unwrap();
        let result = KernelParameter::whole_array(vector, KernelParameterAccess::WriteOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![state, result]).unwrap();
        let update = |early: bool| -> KernelDefinition {
            KernelDefinition::trace(call.clone(), |(references, _)| {
                let source = &references[0];
                let start = source.slice_ranges(&[Some(0..2)])?;
                let middle = source.slice_ranges(&[Some(2..3)])?;
                let end = source.slice_ranges(&[Some(3..4)])?;
                let phases = [[TileStream::rows(&start)], [TileStream::rows(&middle)], [TileStream::rows(&end)]];
                let output = ReferenceView::new(references[1].clone())?;
                source.context().tile_pipeline_phases(&phases, 4, 2, |phase, index, step| {
                    let tile = step.wait(0)?;
                    if early {
                        step.release(0)?;
                    }
                    if (phase, index) == (0, 0) {
                        ReferenceView::new(source.clone())?.index(0, 2)?.write(&tile)?;
                    }
                    if !early {
                        step.release(0)?;
                    }
                    output.clone().index(0, [0, 2, 3][phase] + index)?.write(&tile)
                })
            })
            .unwrap()
        };

        // Releasing the first slot issues the copy for the middle phase while the start phase is active.
        let input = Array::vector(vec![2i32, 3, 5, 7]).unwrap();
        let expected = Array::vector(vec![2i32, 3, 2, 7]).unwrap();
        assert_eq!(update(false).interpret(vec![input], 1), Ok(vec![expected.clone(), expected]));
        assert!(matches!(update(true).verify(), Err(KernelInitializationError::PendingCopyAccess { .. })));
    }

    #[test]
    fn test_tile_pipeline_phases_invalid() {
        let context = TestContext::new();
        let source = context.input(ReferenceType::new(ArrayType::new_static(DataType::I32, [2])).into());
        let index = context.input(ArrayType::scalar(DataType::U32).into());
        for (phases, message) in [
            (vec![], "kernel tile pipelines require at least one phase"),
            (
                vec![[TileStream::rows(&source)], [TileStream::rows(&source)]],
                "kernel tile pipeline phases exceed the bound of 3 tiles",
            ),
            (
                vec![[TileStream::rows(&source)], [TileStream::chunks(&source, 0, 2)]],
                "tile pipeline phases require matching tile types",
            ),
            (
                vec![[TileStream::chunks(&source, 0, 2)], [TileStream::dynamic_blocks(&source, &[2], &[[index]])]],
                "tile pipeline phases require matching input storage",
            ),
            (
                vec![[TileStream::rows(&source).with_release_delay(1)]],
                "manual tile pipeline releases cannot use a release delay",
            ),
        ] {
            let result = context.tile_pipeline_phases(&phases, 3, 2, |_, _, _| unreachable!());
            assert_eq!(result, Err(ProgramError::Type(TypeError::invalid(message))));
        }
        assert!(context.builder().borrow().instructions().is_empty());

        let result = with_kernel_unroll_budget(|| {
            context.tile_pipeline_phases(&[[TileStream::rows(&source)]], 2, 2, |_, _, step| step.wait(0).map(|_| ()))
        });
        assert_eq!(
            result,
            Err(ProgramError::Type(TypeError::invalid(
                "each tile pipeline input must be released before the step ends"
            ))),
        );
    }

    #[test]
    fn test_tile_pipeline_map() {
        let context = TestContext::new();
        let rows = context.input(ReferenceType::new(ArrayType::new_static(DataType::I32, [3])).into());
        let chunks = context.input(ReferenceType::new(ArrayType::new_static(DataType::F32, [1, 6])).into());
        let produced = Cell::new(0);
        let mut consumed = Vec::new();

        // A single input slot can be reused while two products are outstanding. The final product drains in order.
        with_kernel_unroll_budget(|| {
            context.tile_pipeline_map(
                [TileStream::rows(&rows), TileStream::chunks(&chunks, 1, 2)],
                3,
                1,
                2,
                |index, [row, chunk]| {
                    assert_eq!(row.r#type().as_ref(), &ArrayIrType::Array(ArrayType::scalar(DataType::I32)));
                    assert_eq!(
                        chunk.r#type().as_ref(),
                        &ArrayIrType::Array(ArrayType::new_static(DataType::F32, [1, 2]))
                    );
                    produced.set(index + 1);
                    Ok(row)
                },
                |index, _| {
                    consumed.push((index, produced.get()));
                    Ok(())
                },
            )
        })
        .unwrap();

        assert_eq!(consumed, [(0, 2), (1, 3), (2, 3)]);
    }

    #[test]
    fn test_tile_pipeline_map_validation() {
        let context = TestContext::new();
        let source = context.input(ReferenceType::new(ArrayType::new_static(DataType::I32, [1])).into());
        with_kernel_unroll_budget(|| {
            assert_eq!(
                context.tile_pipeline_map(
                    [TileStream::rows(&source)],
                    1,
                    1,
                    0,
                    |_, _| unreachable!(),
                    |_, _| unreachable!()
                ),
                Err(ProgramError::Type(TypeError::invalid("kernel tile pipelines require positive result capacity"))),
            );
            assert_eq!(
                context.tile_pipeline_map(
                    [TileStream::rows(&source)],
                    1,
                    1,
                    1,
                    |_, _| Ok(source.clone()),
                    |_, _| unreachable!()
                ),
                Err(ProgramError::Type(TypeError::invalid("kernel pipeline producers must yield arrays"))),
            );
        });
    }

    #[test]
    fn test_tile_pipeline_loop() {
        let context = TestContext::new();
        let rows = ReferenceType::new(ArrayType::new_static(DataType::I32, [2]));
        let source = context.input(rows.clone().into());
        let left = context.input(rows.clone().into());
        let right = context.input(rows.into());
        let mut calls = 0;

        let result = with_kernel_unroll_budget(|| {
            context.tile_pipeline_loop(&source, 2, 2, 2, vec![left, right], |_, _, mut state| {
                calls += 1;
                state.swap(0, 1);
                Ok(state)
            })
        });

        assert_eq!(calls, 1);
        assert_eq!(
            result,
            Err(ProgramError::Type(TypeError::invalid("kernel tile pipeline carry changed reference identity"))),
        );

        let initial = context.input(ArrayType::scalar(DataType::I32).into());
        let result = with_kernel_unroll_budget(|| {
            context.tile_pipeline_loop(&source, 2, 2, 1, vec![initial], |index, _, _| Ok(vec![index]))
        });
        assert_eq!(result, Err(ProgramError::Type(TypeError::invalid("kernel tile pipeline carry changed type"))));

        let empty = context.input(ReferenceType::new(ArrayType::new_static(DataType::I32, [0])).into());
        let foreign = TestContext::new().input(ArrayType::scalar(DataType::I32).into());
        assert_eq!(
            context.tile_pipeline_loop(&empty, 0, 1, 1, vec![foreign], |_, _, _| unreachable!()),
            Err(ProgramError::MismatchedProgramBuilders),
        );
    }

    #[test]
    fn test_tile_pipeline_loop_index() {
        let rows = ReferenceType::new(ArrayType::new_static(DataType::I32, [4]));
        let (_, program) = TestContext::trace(
            |inputs: Vec<_>| {
                let source = &inputs[0];
                with_kernel_unroll_budget(|| {
                    source.context().tile_pipeline_loop(source, 4, 1, 1, vec![], |_, _, state| Ok(state))
                })
            },
            vec![ArrayIrType::Reference(rows)],
        )
        .unwrap();

        // With one tile per window the original induction value selects the tile directly.
        let (id, copy) = program
            .entry_region_ref()
            .instructions_in_closure()
            .find(|(_, instruction)| matches!(instruction.operation(), KernelOperation::AsyncCopy(_)))
            .unwrap();
        assert_eq!(copy.inputs()[2], program.region(id.region()).unwrap().input_ids()[0]);
    }
}
