//! Tile pipelines in a traced kernel. Each [stream](TileStream) supplies one tile per step. A group issues copies
//! into private scratch slots and waits for each group of tiles in order before reusing its slots.
//!
//! [Static pipelines](KernelContextExtension::tile_pipeline_group) can select rows or complete chunks.
//! [Windowed loops](KernelContextExtension::tile_pipeline_group_loop) select rows by a traced index and drain all
//! pending copies before the next window starts. [Mapped pipelines](KernelContextExtension::tile_pipeline_map)
//! can keep results alive across steps even after their input slots have been reused.

use std::collections::VecDeque;

use ryft_core::{
    Array, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayReferenceTransform, ArrayType, NestedTracingContext,
    ProgramError, ReferenceAccessMode, ReferenceRead, ReferenceReadOperation, ReferenceView, StagingContext, Tracer,
    TypeError, Typed, Value,
};

use crate::authoring::control_flow::{carry_signature, grouped_loop, step_index, validate_carries};
use crate::memory::{AsyncCopyOperation, ScratchOperation, WaitOperation};

use super::{
    KernelContextExtension, KernelReferenceTarget, StaticReference, bind_scratch, charge_unrolled_iterations,
    validate_kernel_tracer, validate_tile_shape,
};

/// One read-only stream in a coordinated tile pipeline. Each stream can have its own element type, rank and tile shape.
/// All streams in a group must yield the same number of tiles.
pub struct TileStream<'a, V: Value<Type = ArrayIrType>> {
    /// An input or a static view of one. The context resolves the view before issuing any copies.
    source: &'a dyn KernelReferenceTarget<V>,

    /// An axis and a positive chunk size. Without this pair each tile drops the leading dimension.
    chunk: Option<(usize, usize)>,
}

impl<'a, V: Value<Type = ArrayIrType>> TileStream<'a, V> {
    /// Selects one tile per leading index. A source of shape `[K, M, N]` yields `K` tiles of shape `[M, N]`.
    #[inline]
    pub fn rows(source: &'a impl KernelReferenceTarget<V>) -> Self {
        Self { source, chunk: None }
    }

    /// Splits `axis` into complete chunks of `width` elements without dropping the axis. For example, splitting
    /// shape `[M, K]` along axis one yields `K / width` tiles of shape `[M, width]`. Staging checks the axis and
    /// rejects zero widths and partial chunks.
    #[inline]
    pub fn chunks(source: &'a impl KernelReferenceTarget<V>, axis: usize, width: usize) -> Self {
        Self { source, chunk: Some((axis, width)) }
    }
}

/// Stage a finite sequence of static selections in the enclosing region.
pub(super) fn tile_pipeline<C: StagingContext<Type = ArrayIrType>, const N: usize>(
    context: &C,
    sources: [TileStream<'_, C::Value>; N],
    maximum_tiles: usize,
    stages: usize,
    consume: impl FnMut(usize, [C::Value; N]) -> Result<(), ProgramError>,
) -> Result<(), ProgramError>
where
    C::Operation: From<ScratchOperation>
        + From<AsyncCopyOperation>
        + From<WaitOperation>
        + From<ReferenceReadOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>>,
{
    let (references, tiles, count) = pipeline_sources(context, &sources, maximum_tiles, stages)?;
    charge_unrolled_iterations(count)?;
    let views = references.into_iter().map(StaticReference::into_view).collect::<Result<Vec<_>, _>>()?;
    pipeline_window(
        context,
        &tiles,
        count,
        stages,
        |index, slots| {
            let mut tokens = Vec::with_capacity(N);
            for (((stream, view), tile), slot) in sources.iter().zip(&views).zip(&tiles).zip(slots) {
                let source = if let Some((axis, width)) = stream.chunk {
                    let mut ranges = vec![None; tile.rank()];
                    ranges[axis] = Some(index * width..(index + 1) * width);
                    view.slice_ranges(&ranges)?
                } else {
                    view.clone().index(0, index)?
                };
                tokens.push(context.async_copy(&source, slot)?);
            }
            Ok((index, tokens))
        },
        consume,
    )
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

    if sources.iter().any(|stream| stream.chunk.is_some()) {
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
            &tiles,
            length,
            stages,
            |offset, slots| {
                let index = step_index(&base, offset)?;
                let mut tokens = Vec::with_capacity(N);
                for (source, slot) in views.iter().zip(slots) {
                    tokens.push(nested.async_copy(&source.clone().dynamic_index(0, &index)?, slot)?);
                }
                Ok((index, tokens))
            },
            |index, values| {
                state = consume(index, values, std::mem::take(&mut state))?;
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
        let reference = StaticReference::new(stream.source, ReferenceAccessMode::Read)?;

        validate_kernel_tracer(context, reference.root)?;

        if !reference.bindings.is_empty() {
            return Err(TypeError::invalid("kernel tile pipelines require a static source view").into());
        }

        validate_tile_shape(&reference.referent)?;

        let mut shape = reference.dimensions.clone();
        let length = if let Some((axis, width)) = stream.chunk {
            let extent = shape.get_mut(axis).ok_or_else(|| TypeError::invalid("invalid kernel tile pipeline axis"))?;
            if width == 0 || !extent.is_multiple_of(width) {
                return Err(TypeError::invalid("kernel tile pipelines require complete positive-width chunks").into());
            }

            let length = *extent / width;
            *extent = width;
            length
        } else if !shape.is_empty() {
            shape.remove(0)
        } else {
            return Err(TypeError::invalid("kernel tile pipelines require a leading tile axis").into());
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

        tiles.push(ArrayType::new_static(reference.referent.data_type(), shape));
        references.push(reference);
    }

    let count = count.ok_or_else(|| TypeError::invalid("kernel tile pipelines require at least one source"))?;

    Ok((references, tiles, count))
}

/// Allocate the private slots before issuing the first group of copies. Each slot holds exactly one pending generation.
/// Only the oldest generation can be consumed, and only its slot can be reused after the consumer returns. The last
/// iterations retire every remaining token without issuing another copy.
fn pipeline_window<C: StagingContext<Type = ArrayIrType>, I, const N: usize>(
    context: &C,
    tiles: &[ArrayType],
    count: usize,
    stages: usize,
    mut issue: impl FnMut(usize, &[C::Value]) -> Result<(I, Vec<C::Value>), ProgramError>,
    mut consume: impl FnMut(I, [C::Value; N]) -> Result<(), ProgramError>,
) -> Result<(), ProgramError>
where
    C::Operation: From<ScratchOperation>
        + From<WaitOperation>
        + From<ReferenceReadOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>>,
{
    let depth = stages.min(count);
    let slots = (0..depth)
        .map(|_| tiles.iter().map(|tile| bind_scratch(context, tile.clone(), 16)).collect::<Result<Vec<_>, _>>())
        .collect::<Result<Vec<_>, _>>()?;
    let mut pending = VecDeque::with_capacity(depth);

    for (index, slot) in slots.into_iter().enumerate() {
        let (position, token) = issue(index, &slot)?;
        pending.push_back((slot, position, token));
    }

    let mut next = depth;
    while let Some((slot, position, token)) = pending.pop_front() {
        for copy in token {
            context.wait(&copy)?;
        }
        let values = slot.iter().map(ReferenceRead::read).collect::<Result<Vec<_>, _>>()?;
        consume(position, values.try_into().unwrap_or_else(|_| unreachable!()))?;
        if next < count {
            let (position, token) = issue(next, &slot)?;
            pending.push_back((slot, position, token));
            next += 1;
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
