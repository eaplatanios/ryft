//! Arithmetic that each computation thread performs on its own row between the matrix products of a product pipeline.
//!
//! The projections of a pipeline leave their results in tensor memory. The loop body then combines those results
//! element by element, possibly with staged tiles and row statistics, into the left-hand side input of the next product
//! or into a tile store. This module keeps that work in registers. Every computation thread evaluates the original
//! instructions, in their original order, for the one row that it owns, so the threads exchange no intermediate values.
//!
//! # Row Ownership
//!
//! With 128 computation threads, thread `t` owns row `t` of every projection and is thread `t % 32` of its warp. For
//! example, thread 36 is thread 4 of warp 1 and reads row 36. The strip number selects the columns that the thread
//! reads from its row.
//!
//! ```text
//!                `products[0]`, 128 columns         `products[1]`, 128 columns
//!                0    16   32        112  128       0    16   32        112  128
//!              ┌────┬────┬────┬┄┄┄┄┬────┐         ┌────┬────┬────┬┄┄┄┄┬────┐
//!   thread 0   │ s0 │ s1 │ s2 │    │ s7 │         │ s0 │ s1 │ s2 │    │ s7 │   row 0
//!              ├────┼────┼────┼┄┄┄┄┼────┤         ├────┼────┼────┼┄┄┄┄┼────┤
//!       ┆      ┆    ┆    ┆    ┆    ┆    ┆         ┆    ┆    ┆    ┆    ┆    ┆     ┆
//!              ├────┼────┼────┼┄┄┄┄┼────┤         ├────┼────┼────┼┄┄┄┄┼────┤
//!   thread 127 │ s0 │ s1 │ s2 │    │ s7 │         │ s0 │ s1 │ s2 │    │ s7 │   row 127
//!              └────┴────┴────┴┄┄┄┄┴────┘         └────┴────┴────┴┄┄┄┄┴────┘
//! ```
//!
//! [`Lowering::compute_rows`] holds complete rows in registers. [`Lowering::publish_product_rows`] instead works on
//! one strip at a time. It reads the [`STRIP`] columns of strip `s0` from both projections, computes and stores the
//! matching columns of its results, and only then reads `s1`. A thread therefore never holds both complete rows.
//! The split-product schedule divides the rows differently, as [`Lowering::publish_split_product_rows`] illustrates.
//!
//! # Planning
//!
//! [`Rows::new`] walks the loop body backwards from the values that the pipeline consumes, which are the left-hand side
//! input of the update, the factor that rescales the sum, the next values of the row scalars that the loop carries, and
//! the stored tiles. It records how many elements of each value one thread needs. This number is the _width_ of the
//! value and it is zero, one, or the number of `columns` of a projection. The walk ends at the following sources.
//!
//!   | Source                                 | Shape                       | Width          | Contents              |
//!   | -------------------------------------- | --------------------------- | -------------- | --------------------- |
//!   | Scalar, dimension or table entry       | One element                 | 1              | Same for every thread |
//!   | Row scalar, carried or invariant       | `[rows]` or `[rows, 1]`     | 1              | Element `t`           |
//!   | Projection                             | `[rows, columns]`           | `columns`      | Row `t`               |
//!   | Read-only tile with a single row       | `columns` elements          | `columns`      | Same for every thread |
//!   | Staged tile with a row for each thread | `[128]` or `[128, columns]` | 1 or `columns` | Row `t`               |
//!
//! A reduction over the columns of a row also has width one, because each thread computes the statistic of its own row.
//! A staged tile in the last case can have a different shape when the loop loads it, because [`tile_elements`] follows
//! its elements through reshapes, transpositions and broadcasts, and [`StagedRow`] describes where each row starts.
//!
//! The plan declines a body in which a thread would need an element of another row, an input that is not staged, or the
//! same value once as a row and once as a scalar. The caller then falls back to another lowering of the loop.
//! [`ProductPipeline`](crate::kernels::gpu::lowering::products::ProductPipeline) builds one [`Rows`] for each loop in
//! its chain and [`DualProducts`](crate::kernels::gpu::lowering::dual::DualProducts) builds one for its single loop.
//!
//! # Emission
//!
//!   | Function                                 | Schedule                      | Results                             |
//!   | ---------------------------------------- | ----------------------------- | ----------------------------------- |
//!   | [`Lowering::compute_rows`]               | Product pipeline in one block | Registers that the caller stores    |
//!   | [`Lowering::publish_product_rows`]       | Whole-product schedule        | Three `BF16` tiles in shared memory |
//!   | [`Lowering::publish_split_product_rows`] | Split-product dual products   | Tiles in shared or tensor memory    |
//!
//! All three load the staged inputs, load the projections and evaluate the instructions. None of them makes its results
//! visible to other threads at the end. The caller fences the stores and then signals or joins the consumers.
//!
//! A thread subtracts the row maximum from two scores at a time. In the backward pass, adjacent scores can belong
//! to different queries and have different maxima. The thread rounds adjacent weights to `BF16` together for a matrix
//! product and keeps the `F32` weights for the gradient computation. By default, reductions fold columns in order.
//! [Reassociation](crate::kernels::gpu::Options::with_reassociated_rows) lets a thread maintain four or eight
//! partial sums or maxima for a complete `F32` row. This does not change which thread owns each element.
//!
//! # Selections
//!
//! Masking a row repeats one comparison in every column. When the plan finds an ordered `U32` comparison that guards
//! enough selections, [`Lowering::all_columns`] first tries to prove from the bounds of its inputs that the comparison
//! is true in every column of every row that the warp owns. If the proof succeeds at run time, each selection takes its
//! true input without evaluating the comparison. Otherwise, a fallback block evaluates the comparison for every column.
//! Both paths produce the same values, because a selection with a true predicate returns its true input.

use std::f32::consts::{LN_2, LOG2_E};
use std::iter::once;
use std::mem::take;

use ryft_core::{
    Accuracy, Array, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayMemberType, ArrayOperation, AtomId,
    ComparisonDirection, DataType, ReductionKind, RegionRef, Typed,
};
use ryft_kernels::{KernelExtension, KernelOperation};
use ryft_mlir::dialects::arith::IntegerComparisonPredicate;
use ryft_mlir::dialects::builtin::VectorTypeDimension;
use ryft_mlir::dialects::nvvm::{SharedSpace, Tcgen05FenceKind, Tcgen05WaitKind};
use ryft_mlir::dialects::vector::BitCastArguments;
use ryft_mlir::dialects::{arith, gpu, llvm, nvvm, scf, vector};
use ryft_mlir::{Attribute, Block, DetachedBlock, Operation, Type, TypeRef, UnknownLocationRef, Value};

use crate::kernels::gpu::lowering::arrays::{
    element_bits, integer_predicate, is_pointwise, one_bits, reduction_identity, splat,
};
use crate::kernels::gpu::lowering::dual::PACKED_OFFSET;
use crate::kernels::gpu::lowering::dual::split_products::SplitProductBarriers;
use crate::kernels::gpu::lowering::module::element_type;
use crate::kernels::gpu::lowering::pipeline::MATRIX_COLUMNS;
use crate::kernels::gpu::lowering::validation::atom_use_counts;
use crate::kernels::gpu::lowering::{KernelValue, Lowering, append, shape};
use crate::kernels::gpu::scheduling::placement::Completion;
use crate::kernels::gpu::scheduling::split_products::{FragmentJoin, READERS_DONE, SOURCE_RELEASED};
use crate::kernels::gpu::{CubicExp2, Error, Exponential, RowReduction};

/// Number of columns to read at a time from each projection when a thread owns 64 or 128 columns.
/// A thread that owns only 32 columns can compute them all at once.
const STRIP: usize = 16;

/// A row update that can start a fragmented sum with an independent scalar.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) struct SumSeed {
    /// Output of the original sum, before any reshape.
    reduction: AtomId,

    /// Other input to the addition, evaluated before the first fragment.
    seed: AtomId,

    /// Carried result of the addition, replaced by the seeded sum.
    update: AtomId,
}

/// Plan for the values that one thread computes for its own row in one iteration of a product loop.
///
/// Planning builds an instance with [`Rows::new`] for each loop that a product pipeline or a pair of dual products
/// replaces. Emission passes it back to [`Lowering::compute_rows`], [`Lowering::publish_product_rows`] or
/// [`Lowering::publish_split_product_rows`] together with the same loop body. Every [`AtomId`] refers to that body.
pub(super) struct Rows {
    /// Number of logical rows. In a split-product schedule each block owns half of them.
    height: usize,

    /// Number of elements that each thread needs of each body atom, indexed by atom. Zero skips the atom, one selects a
    /// scalar, and any other value is the number of columns of a complete row.
    widths: Vec<usize>,

    /// Projections in the order of their columns in tensor memory. All of them have the same number of columns. Empty
    /// if the rows come from staged inputs.
    products: Vec<AtomId>,

    /// Left-hand side input to the accumulating product, before block quantization if needed. Absent if the loop has no
    /// update or if the rows feed their products through `stores`.
    left: Option<AtomId>,

    /// Arrays whose rows the loop stores, in store order. Each thread writes the consecutive elements of its own row.
    /// For dual products these are the left-hand side inputs of the two sums. Shape changes between the array and the
    /// store are already removed.
    stores: Vec<AtomId>,

    /// Arrays read directly from a staged tile in which every thread has its own row, with the position of that row.
    /// The instructions that produce these arrays are never evaluated.
    staged: Vec<(AtomId, StagedRow)>,

    /// Scalar applied to this row of the running sum before the update, if the loop rescales the sum.
    factor: Option<AtomId>,

    /// Body outputs that replace the row scalars together at the end of each iteration, in carry order.
    updates: Vec<AtomId>,

    /// Comparison that [`Lowering::all_columns`] tries to prove, so that an entire warp can skip evaluating it at one
    /// or more selections.
    predicate: Option<AtomId>,

    /// Selection whose comparison runs on the first projection before loading the other operand.
    projection_mask: Option<AtomId>,

    /// Unconverted true operand of the masked shift, only for an opted-in fused exponential.
    base_two_shift: Option<AtomId>,

    /// Whether each body atom is an ordered comparison of consecutive unsigned columns with one bound per row, indexed
    /// by atom. [`Lowering::compare_columns`] emits these comparisons using offsets from the first column.
    relative: Vec<bool>,

    /// Whether a needed `F32` sum or maximum can use independent accumulators in this loop.
    can_reassociate: bool,

    /// Eligible exponential outputs and the two inputs of their defining differences.
    differences: Vec<(AtomId, [AtomId; 2])>,

    /// Estimated number of scalar operations per thread and iteration, after unrolling the reductions and repeating the
    /// predicate at each selection. Masked rows count at least twice, once for each path of [`Lowering::fragment_rows`]
    /// and [`Lowering::publish_split_product_rows`].
    work: usize,
}

impl Rows {
    /// Plans the row arithmetic of a loop body by walking its instructions backwards from the requested values.
    ///
    /// Returns `None` if a thread would need an element of a different row, an input that is not staged, or the same
    /// value with two different widths. It also declines unsupported operations, literals whose elements differ, and
    /// stores of partial 16-byte groups. The caller then abandons the product pipeline or the dual products.
    ///
    /// # Parameters
    ///
    ///   - `body`: Body region of the loop.
    ///   - `columns`: Number of columns of every projection and of `left`.
    ///   - `products`: Projections in the order of their tensor memory columns. The rows must read each of them.
    ///     Each projection has 128 rows, or 256 for paired row groups and wide split products. With sums in registers
    ///     it can also have 64 rows.
    ///   - `left`: Left-hand side input of the update before any block quantization, if the loop has an update.
    ///   - `factor`: Value that rescales the running sum, if any. Each thread needs one element of it.
    ///   - `carries`: Positions of the loop state that hold one scalar per row and change across iterations.
    ///   - `available`: Staged tiles, table entries and invariant rows supplied to the computation warps.
    ///   - `stored`: Values that the caller stores, in store order. A product pipeline passes the values of its tile
    ///     stores and dual products pass the left-hand side inputs of their two sums.
    pub(super) fn new<Extension: KernelExtension>(
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        columns: usize,
        products: Vec<AtomId>,
        left: Option<AtomId>,
        factor: Option<AtomId>,
        carries: &[usize],
        available: &[AtomId],
        stored: &[AtomId],
    ) -> Option<Self> {
        let array = |id: AtomId| body.atoms()[id.index()].r#type().as_array_type().ok().cloned();
        let dimensions = |id| array(id)?.static_dimensions();
        let height = match products.as_slice() {
            [first] if left.is_some() && matches!(dimensions(*first)?.as_slice(), [256, 64 | 128]) => 256,
            [first, _] if left.is_none() && dimensions(*first)? == [256, 128] => 256,
            _ if products.first().copied().or(left).and_then(dimensions).is_some_and(|shape| shape[0] == 64) => 64,
            _ => 128,
        };
        if products.iter().any(|&product| dimensions(product).as_deref() != Some(&[height, columns])) {
            return None;
        }

        let mut widths = vec![0; body.atoms().len()];
        if let Some(left) = left {
            if dimensions(left)? != [height, columns]
                || !matches!(
                    array(left)?.data_type(),
                    DataType::F16 | DataType::BF16 | DataType::F32 | DataType::F8E4M3FN
                )
            {
                return None;
            }
            widths[left.index()] = columns;
        }

        // A stored tile usually flattens the rows. Look through shape changes, which keep the order of the elements.
        let mut stores = Vec::with_capacity(stored.len());
        for &value in stored {
            let mut value = value;
            let width = loop {
                match dimensions(value)?.as_slice() {
                    &[rows] | &[rows, 1] if rows == height => break 1,
                    &[rows, width] if rows == height && width == columns => break width,
                    _ => {}
                }

                let producer = body.instructions().iter().find(|producer| producer.outputs() == [value])?;
                let KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Reshape(_))) =
                    producer.operation()
                else {
                    return None;
                };

                value = producer.inputs()[0];
            };

            let data_type = array(value)?.data_type();
            let bits = data_type.bit_width();
            if !matches!(bits, 16 | 32) && data_type != DataType::F8E4M3FN
                || width > 1 && !(bits * width).is_multiple_of(128)
            {
                return None;
            }

            require_width(&mut widths, value, width)?;

            stores.push(value);
        }

        // The 256-row schedule stages only column vectors shared by all rows. A 128-element vector cannot
        // supply one scalar per logical row in this schedule.
        let candidates = if height <= 128 { staged_rows(body, available, height, columns) } else { Vec::new() };
        let mut selected = Vec::new();

        let mut updates = Vec::with_capacity(carries.len());
        for &position in carries {
            let update = body.output_ids()[position];
            if !matches!(dimensions(update)?.as_slice(), [rows] | [rows, 1] if *rows == height) {
                return None;
            }
            updates.push(update);
        }

        for &output in updates.iter().chain(&factor) {
            require_width(&mut widths, output, 1)?;
        }

        let mut differences = Vec::new();
        let mut can_reassociate = false;
        let mut work = 0usize;
        let mut selections = vec![0usize; widths.len()];

        // Choose the comparison that guards the most selections. It must guard at least two, or at least one if the
        // loop stores tiles, because a single selection can guard a stored tile. The walk visits users before
        // producers, so ties go to the outer guard.
        let mut uses = usize::from(stores.is_empty());
        let mut predicate = None;
        for instruction in body.instructions().iter().rev() {
            let [output] = instruction.outputs() else {
                // The caller encodes the completed rows. No row operation may read one of the encoded outputs.
                if instruction.outputs().iter().any(|output| widths[output.index()] != 0) {
                    return None;
                }
                continue;
            };

            let width = widths[output.index()];
            if width == 0 || products.contains(output) {
                continue;
            }

            work = work.checked_add(width)?;

            // Every thread has its own elements of this array in the slot, so none of its producers need evaluation.
            if let Some(&(_, row)) = candidates.iter().find(|(atom, row)| atom == output && row.width == width) {
                selected.push((*output, row));
                continue;
            }

            let inputs = instruction.inputs();
            match instruction.operation() {
                KernelOperation::TileLoad(_) if available.contains(output) => {
                    // A table entry is a scalar. Other staged inputs supply the same contiguous row to every thread.
                    if array(*output)?.element_count().ok()?? != width
                        || width == 1 && !matches!(array(*output)?.data_type(), DataType::U8 | DataType::U32)
                    {
                        return None;
                    }
                }
                KernelOperation::Portable(ArrayIrOperation::Dimension(_)) => {
                    for &input in inputs {
                        require_width(&mut widths, input, 1)?;
                    }
                }
                KernelOperation::Portable(ArrayIrOperation::DimensionToScalar(_)) => {
                    require_width(&mut widths, inputs[0], 1)?;
                }
                KernelOperation::Portable(ArrayIrOperation::Array(operation)) => {
                    let shape = dimensions(*output)?;
                    let local = match shape.as_slice() {
                        [] => width == 1,
                        [size] => *size == width || *size == height && width == 1,
                        [rows, size] => (*rows == 1 || *rows == height) && *size == width,
                        _ => false,
                    };

                    if !local {
                        return None;
                    }

                    match operation {
                        ArrayOperation::Zero(_)
                        | ArrayOperation::ZeroLike(_)
                        | ArrayOperation::One(_)
                        | ArrayOperation::OneLike(_)
                        | ArrayOperation::FillLike(_)
                        | ArrayOperation::Iota(_)
                        | ArrayOperation::IotaLike(_) => {}
                        ArrayOperation::Constant(constant) => {
                            splat(constant.value())?;
                        }
                        ArrayOperation::Reshape(_) => require_width(&mut widths, inputs[0], width)?,
                        ArrayOperation::Transpose(transpose) => {
                            if shape.iter().filter(|&&size| size > 1).count() > 1
                                && transpose.permutation().normalize(shape.len()).ok()? != [0, 1]
                            {
                                return None;
                            }
                            require_width(&mut widths, inputs[0], width)?;
                        }
                        ArrayOperation::Reduce(reduction)
                            if reduction.axes() == [1] && width == 1 && dimensions(inputs[0])? == [height, columns] =>
                        {
                            require_width(&mut widths, inputs[0], columns)?;
                            can_reassociate |= columns >= 8
                                && columns.is_multiple_of(8)
                                && matches!(reduction.kind(), ReductionKind::Sum | ReductionKind::Max)
                                && array(*output)?.data_type() == DataType::F32;
                            let passes = if reduction.kind() == ReductionKind::LogSumExp { 2 } else { 1 };
                            work = work.checked_add(columns * passes)?;
                        }
                        ArrayOperation::Broadcast(_) | ArrayOperation::BroadcastLike(_) => {
                            let axes = match operation {
                                ArrayOperation::Broadcast(broadcast) => broadcast.output_axes(),
                                ArrayOperation::BroadcastLike(broadcast) => broadcast.output_axes(),
                                _ => unreachable!(),
                            };
                            let input = dimensions(inputs[0])?;

                            if !axes.is_sorted() {
                                return None;
                            }

                            let varies =
                                input.last() == Some(&width) && axes.last().is_some_and(|axis| axis + 1 == shape.len());
                            require_width(&mut widths, inputs[0], if varies { width } else { 1 })?;
                        }
                        _ if is_pointwise(operation) => {
                            if let ArrayOperation::Exp(exp) = operation
                                && exp.accuracy() == Accuracy::Default
                                && width.is_multiple_of(2)
                                && array(*output)?.data_type() == DataType::F32
                                && let Some(sub) = body.instructions().iter().find(|op| op.outputs() == [inputs[0]])
                                && matches!(
                                    sub.operation(),
                                    KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Sub(_)))
                                )
                                && !candidates.iter().any(|(id, row)| *id == inputs[0] && row.width == width)
                                && let &[x, y] = sub.inputs()
                            {
                                differences.push((*output, [x, y]));
                            }

                            if width == columns && matches!(operation, ArrayOperation::Select(_)) {
                                selections[inputs[0].index()] += 1;
                            }

                            if width == columns
                                && selections[output.index()] > uses
                                && let ArrayOperation::Compare(compare) = operation
                                && !matches!(
                                    compare.direction(),
                                    ComparisonDirection::Equal | ComparisonDirection::NotEqual,
                                )
                                && array(inputs[0])?.data_type() == DataType::U32
                            {
                                uses = selections[output.index()];
                                predicate = Some(*output);
                            }

                            for &input in inputs {
                                let varies = dimensions(input)?.last() == Some(&width);
                                require_width(&mut widths, input, if varies { width } else { 1 })?;
                            }
                        }
                        _ => return None,
                    }
                }
                _ => return None,
            }
        }

        for &product in &products {
            if widths[product.index()] != columns {
                return None;
            }
        }

        for (position, input) in body.input_ids().iter().enumerate() {
            if widths[input.index()] == 0 {
                continue;
            }

            let valid = match body.atoms()[input.index()].r#type().as_ref() {
                ArrayIrType::Array(array) => {
                    array.rank() == 0
                        || carries.contains(&position)
                        || available.contains(input)
                            && body.output_ids().get(position) == Some(input)
                            && matches!(array.static_shape()?.dimensions(), [rows] | [rows, 1] if *rows == height)
                }
                ArrayIrType::Dimension(_) => true,
                ArrayIrType::Reference(_) => false,
            };

            if !valid || widths[input.index()] != 1 {
                return None;
            }
        }

        for (atom, &width) in body.atoms().iter().zip(&widths) {
            if width != 0
                && let Some(ArrayIrValue::Array(value)) = atom.as_constant()
            {
                splat(value)?;
            }
        }

        // A relative comparison translates its bound once with two operations. Each column then needs four operations
        // in addition to the one already counted, because the result must be corrected for wrapping subtraction.
        let relative = Self::relative_comparisons(body, &widths)?;
        let comparisons = relative.iter().filter(|&&relative| relative).count();
        work = work.checked_add(comparisons.checked_mul(2 + 4 * columns)?)?;

        // Each selection can evaluate the predicate again in its own fallback block. Charging all of the work once per
        // selection bounds that cost. Charge it at least twice, because a masked row can also have a complete path of
        // its own for warps without a masked column.
        if let Some(predicate) = predicate {
            work = work.checked_mul(selections[predicate.index()].max(2))?;
        }

        Some(Self {
            height,
            widths,
            products,
            left,
            stores,
            staged: selected,
            factor,
            updates,
            predicate,
            projection_mask: None,
            base_two_shift: None,
            relative,
            can_reassociate,
            differences,
            work,
        })
    }

    /// Move the mask only when the first projection and selected shift are private to one exponential difference. The
    /// caller assumes finite projection and shift values.
    pub(super) fn mask_projection<Extension: KernelExtension>(
        &mut self,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        base_two: bool,
    ) -> Option<()> {
        let &projection = self.products.first()?;
        let predicate = self.predicate?;
        let uses = atom_use_counts(body);
        if uses[projection.index()] != 1 || uses[predicate.index()] != 1 {
            return None;
        }

        let &(exp, [_, selected]) = self.differences.iter().find(|(_, [x, _])| *x == projection)?;
        let producer = |id: AtomId| body.instructions().iter().find(|op| op.outputs() == [id]);
        let &[difference] = producer(exp)?.inputs() else { return None };
        if uses[difference.index()] != 1 || uses[selected.index()] != 1 {
            return None;
        }

        let select = producer(selected)?;
        let &[condition, visible, other] = select.inputs() else { return None };
        if predicate != condition
            || !matches!(
                select.operation(),
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Select(_)))
            )
        {
            return None;
        }

        // Accept a literal infinity or the scalar quotient used by portable programs.
        let bits = |id: AtomId| {
            let ArrayIrValue::Array(value) = body.atoms()[id.index()].as_constant()? else { return None };
            (value.r#type().data_type() == DataType::F32).then(|| splat(value)).flatten()
        };
        if bits(other) != Some(u64::from(f32::INFINITY.to_bits())) {
            let div = producer(other)?;
            let &[one, zero] = div.inputs() else { return None };
            if !matches!(div.operation(), KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Div(_))))
                || bits(one) != Some(u64::from(1.0f32.to_bits()))
                || bits(zero) != Some(0)
            {
                return None;
            }
        }

        // Only scalar captures and index arithmetic may feed the early comparison. Reading a staged tile here would
        // bypass that tile's own acquisition.
        let needed = self.required_widths(body, [predicate], None);
        if self.products.iter().chain(self.staged.iter().map(|(id, _)| id)).any(|id| needed[id.index()] != 0)
            || body.input_ids().iter().any(|id| needed[id.index()] > 1)
            || body.instructions().iter().any(|op| {
                matches!(op.operation(), KernelOperation::TileLoad(_))
                    && op.outputs().iter().any(|id| needed[id.index()] != 0)
            })
        {
            return None;
        }

        // Only bypass the scale for the fused argument. Other consumers still need natural units.
        if base_two
            && let Some(scale) = producer(visible)
            && matches!(scale.operation(), KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Mul(_))))
            && let &[original, factor] = scale.inputs()
            && bits(factor) == Some(u64::from(LN_2.to_bits()))
        {
            self.base_two_shift = Some(original);
        }

        self.projection_mask = Some(selected);

        Some(())
    }

    /// Whether the shift already has the units used by the base-two exponential.
    pub(super) fn has_base_two_shift(&self) -> bool {
        self.base_two_shift.is_some()
    }

    /// Whether a selection masks the projected values before exponentiation.
    pub(super) fn masks_projection(&self) -> bool {
        self.projection_mask.is_some()
    }

    /// The mix operates on full rows, even when the two fragments have different widths.
    pub(super) fn can_mix_exp2(&self) -> bool {
        self.differences.iter().any(|(output, _)| self.widths[output.index()] == 128)
    }

    /// Whether the row computation has an exponential whose input is a difference.
    pub(super) fn can_fuse_differences(&self) -> bool {
        !self.differences.is_empty()
    }

    /// Returns whether this loop has an eligible reduction among the values the pipeline uses.
    pub(super) fn can_reassociate(&self) -> bool {
        self.can_reassociate
    }

    /// Finds one carried addition whose sum is available across both fragments of the update input. The caller must
    /// evaluate the seed with the initial scalars and enable reassociated sums.
    pub(super) fn sum_seed<Extension: KernelExtension>(
        &self,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    ) -> Option<SumSeed> {
        let left = self.left?;
        let columns = self.widths[left.index()];
        if !self.can_reassociate() || columns < 8 || !columns.is_multiple_of(8) {
            return None;
        }

        let uses = atom_use_counts(body);

        let producer = |id: AtomId| body.instructions().iter().find(|op| op.outputs() == [id]);

        let float =
            |id: AtomId| body.atoms()[id.index()].r#type().as_array_type().unwrap().data_type() == DataType::F32;

        let scalar = |id: AtomId| self.widths[id.index()] == 1 && float(id);

        let reduction = |mut id: AtomId| loop {
            // Count every instruction input and region output, including users outside the row plan.
            if uses[id.index()] != 1 || !scalar(id) {
                return None;
            }

            let op = producer(id)?;
            let &[input] = op.inputs() else { return None };
            let KernelOperation::Portable(ArrayIrOperation::Array(operation)) = op.operation() else { return None };
            match operation {
                ArrayOperation::Reshape(_) => id = input,
                ArrayOperation::Reduce(sum) if sum.kind() == ReductionKind::Sum && float(input) => {
                    return Some((id, input));
                }
                _ => return None,
            }
        };

        let mut found = None;
        for &update in &self.updates {
            let Some(add) = producer(update) else { continue };
            if !matches!(add.operation(), KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Add(_))))
                || !scalar(update)
            {
                continue;
            }

            let &[a, b] = add.inputs() else { return None };
            let (seed, sum, input) = match (reduction(a), reduction(b)) {
                (Some((sum, input)), None) => (b, sum, input),
                (None, Some((sum, input))) => (a, sum, input),
                (Some(_), Some(_)) => return None,
                _ => continue,
            };

            if !scalar(seed) || found.is_some() || uses[update.index()] != 1 {
                return None;
            }

            // Check the full computation and the path that skips an all-true mask. The seed may need additional scalar
            // work but no additional full rows before the first fragment.
            for predicate in once(None).chain(self.predicate.map(Some)) {
                let row = self.required_widths(body, [left], predicate);
                let scalars = body.instructions().iter().flat_map(|op| op.outputs().iter().copied());
                let roots = scalars.filter(|id| row[id.index()] == 1).chain(self.factor);
                let initial = self.required_widths(body, roots, predicate);
                let needed = self.required_widths(body, [seed], predicate);
                if row[input.index()] != columns
                    || initial[sum.index()] != 0
                    || needed[sum.index()] != 0
                    || needed.iter().zip(initial).any(|(&width, ready)| width > 1 && ready == 0)
                {
                    return None;
                }
            }

            found = Some(SumSeed { reduction: sum, seed, update });
        }

        found
    }

    /// Returns the number of logical rows.
    pub(super) fn height(&self) -> usize {
        self.height
    }

    /// Returns whether four threads can share each row in the pairs of columns that a WGMMA product assigns to them.
    /// Every reduction then has to combine 32-bit elements of the four threads, which a warp can exchange directly.
    pub(super) fn supports_fragments<Extension: KernelExtension>(
        &self,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    ) -> bool {
        self.widths.iter().all(|&width| width <= 1 || width.is_multiple_of(8))
            && body.instructions().iter().all(|instruction| {
                let KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Reduce(_))) =
                    instruction.operation()
                else {
                    return true;
                };
                let output = instruction.outputs()[0];
                self.widths[output.index()] == 0
                    || matches!(
                        body.atoms()[output.index()].r#type().as_array_type().unwrap().data_type(),
                        DataType::F32 | DataType::I32 | DataType::U32
                    )
            })
    }

    /// Returns the number of elements of each body atom that a thread computes for one row if four threads share it.
    /// Refer to [`Lowering::compute_fragment`]. Zero skips the atom and one selects a scalar, which every thread has.
    pub(super) fn fragment_widths(&self) -> Vec<usize> {
        self.widths.iter().map(|&width| if width > 1 { width / 4 } else { width }).collect()
    }

    /// Whether the rows rescale the sum before each update.
    pub(super) fn rescales(&self) -> bool {
        self.factor.is_some()
    }

    /// Returns the estimated number of scalar operations that one thread evaluates per iteration, including the
    /// unrolled steps of each row reduction.
    ///
    /// The source limit on instructions counts a row operation once, although emission repeats it for every column. The
    /// caller therefore abandons its schedule if this estimate exceeds the
    /// [limit](crate::kernels::gpu::Options::maximum_instructions).
    pub(super) fn work(&self) -> usize {
        self.work
    }

    /// Returns whether a thread can compute both stored rows from one range of columns at a time.
    ///
    /// This requires two `F32` projections and two stored tiles of type `data_type`, each with 128 columns, and no
    /// reduction among the needed instructions. A reduction would combine elements across strips. Dual products always
    /// divide the columns of a row, so planning declines them if this function returns `false`.
    pub(super) fn supports_strips<Extension: KernelExtension>(
        &self,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        data_type: DataType,
    ) -> bool {
        self.products.len() == 2
            && self.stores.len() == 2
            && self.products.iter().all(|id| {
                self.widths[id.index()] == 128
                    && body.atoms()[id.index()].r#type().as_array_type().unwrap().data_type() == DataType::F32
            })
            && self.stores.iter().all(|id| {
                self.widths[id.index()] == 128
                    && body.atoms()[id.index()].r#type().as_array_type().unwrap().data_type() == data_type
            })
            && !body.instructions().iter().any(|instruction| {
                matches!(
                    instruction.operation(),
                    KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Reduce(_)))
                ) && self.widths[instruction.outputs()[0].index()] != 0
            })
    }

    /// Returns whether the second stored tile needs the first projection but not the second one.
    ///
    /// The split-product schedule then publishes the second tile as soon as the first projection completes, and the
    /// product that reads the tile can start while the second projection is still in flight. Otherwise the threads wait
    /// for both projections before they compute either tile. The answer includes the inputs of every selection
    /// predicate, so the first projection suffices even on partial tiles, where the fallback evaluates the predicate.
    pub(super) fn supports_early_store<Extension: KernelExtension>(
        &self,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    ) -> bool {
        let [first, second] = self.products.as_slice() else { return false };
        let [_, output] = self.stores.as_slice() else { return false };
        let widths = self.required_widths(body, [*output], None);
        widths[first.index()] != 0 && widths[second.index()] == 0
    }

    /// The early publication reads its own vector and cannot depend on the second vector, even on the boundary path.
    /// Bounds used to select the fast path are also computed before the second wait.
    pub(super) fn separate_row_inputs<Extension: KernelExtension>(
        &self,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        [early, late]: [AtomId; 2],
    ) -> bool {
        let [second, first] = self.stores.as_slice() else { return false };
        let initial = self.required_widths(body, [*first], None);
        let remaining = self.required_widths(body, [*second], None);
        initial[early.index()] != 0
            && initial[late.index()] == 0
            && remaining[late.index()] != 0
            && self.predicate.is_none_or(|id| self.required_widths(body, [id], None)[late.index()] == 0)
    }

    /// Marks the ordered `U32` comparisons that have a shifted column index (e.g., `start + column`) as their left-hand
    /// side input and one bound per row as their right-hand side input. The result has one flag per body atom.
    ///
    /// [`Lowering::compare_columns`] rewrites these comparisons relative to the first column, where the offset of each
    /// column is a constant. Translating arbitrary inputs to a common origin would add work without eliminating any
    /// arithmetic per column.
    fn relative_comparisons<Extension: KernelExtension>(
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        widths: &[usize],
    ) -> Option<Vec<bool>> {
        /// How the elements of a value vary across the columns of one row.
        #[derive(Copy, Clone)]
        enum Columns {
            /// One element for the entire row.
            Uniform,

            /// The column index itself.
            Index,

            /// The column index plus one or more uniform values.
            Shifted,

            /// Any other row.
            Other,
        }

        let array = |id: AtomId| body.atoms()[id.index()].r#type().as_array_type().ok().cloned();
        let mut columns = widths
            .iter()
            .map(|&width| if width == 1 { Columns::Uniform } else { Columns::Other })
            .collect::<Vec<_>>();
        let mut relative = vec![false; widths.len()];
        for instruction in body.instructions() {
            let [output] = instruction.outputs() else { continue };
            if widths[output.index()] <= 1 {
                continue;
            }

            let KernelOperation::Portable(ArrayIrOperation::Array(operation)) = instruction.operation() else {
                continue;
            };
            let inputs = instruction.inputs();
            let input = |index: usize| columns[inputs[index].index()];

            columns[output.index()] = match operation {
                ArrayOperation::Iota(iota) if iota.dimension() + 1 == array(*output)?.rank() => Columns::Index,
                ArrayOperation::IotaLike(iota) if iota.dimension() + 1 == array(*output)?.rank() => Columns::Index,
                ArrayOperation::Reshape(_)
                | ArrayOperation::Transpose(_)
                | ArrayOperation::Broadcast(_)
                | ArrayOperation::BroadcastLike(_) => input(0),
                ArrayOperation::Add(_) => match (input(0), input(1)) {
                    (Columns::Index | Columns::Shifted, Columns::Uniform)
                    | (Columns::Uniform, Columns::Index | Columns::Shifted) => Columns::Shifted,
                    _ => Columns::Other,
                },
                ArrayOperation::Compare(compare)
                    if matches!((input(0), input(1)), (Columns::Shifted, Columns::Uniform))
                        && array(inputs[0])?.data_type() == DataType::U32
                        && !matches!(
                            compare.direction(),
                            ComparisonDirection::Equal | ComparisonDirection::NotEqual,
                        ) =>
                {
                    relative[output.index()] = true;
                    Columns::Other
                }
                _ => Columns::Other,
            };
        }

        Some(relative)
    }

    /// Returns the widths that the enclosing block evaluates when each selection on `predicate` has a fallback block.
    ///
    /// The enclosing block still computes both data inputs of each selection. The result omits the predicate and its
    /// producers unless another output still reads them. Every other width is unchanged, so all remaining readers keep
    /// their original column indices.
    fn direct_widths<Extension: KernelExtension>(
        &self,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        predicate: AtomId,
    ) -> Vec<usize> {
        let outputs = self.left.iter().chain(&self.factor).chain(&self.updates).chain(&self.stores);
        self.required_widths(body, outputs.copied(), Some(predicate))
    }

    /// Traces `outputs` back to their sources and returns the planned width of every atom that they need. All other
    /// atoms have width zero.
    ///
    /// The walk stops at projections, tile loads and staged rows. If `predicate` is present, selections on that value
    /// do not count as readers of it.
    fn required_widths<Extension: KernelExtension>(
        &self,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        outputs: impl IntoIterator<Item = AtomId>,
        predicate: Option<AtomId>,
    ) -> Vec<usize> {
        let mut widths = vec![0; self.widths.len()];
        for root in outputs {
            widths[root.index()] = self.widths[root.index()];
        }

        for instruction in body.instructions().iter().rev() {
            let [output] = instruction.outputs() else { continue };
            if widths[output.index()] == 0
                || self.products.contains(output)
                || self.staged.iter().any(|(atom, _)| atom == output)
                || matches!(instruction.operation(), KernelOperation::TileLoad(_))
            {
                continue;
            }

            let inputs = instruction.inputs();
            let inputs = match instruction.operation() {
                KernelOperation::Portable(ArrayIrOperation::Array(operation)) => match operation {
                    ArrayOperation::ZeroLike(_)
                    | ArrayOperation::OneLike(_)
                    | ArrayOperation::FillLike(_)
                    | ArrayOperation::IotaLike(_) => continue,
                    ArrayOperation::BroadcastLike(_) => &inputs[..1],
                    ArrayOperation::Select(_) if Some(inputs[0]) == predicate => &inputs[1..],
                    _ => inputs,
                },
                _ => inputs,
            };
            for id in inputs {
                widths[id.index()] = self.widths[id.index()];
            }
        }

        widths
    }
}

/// Determines how [`Lowering::evaluate_rows`] emits each selection on the planned predicate.
#[derive(Copy, Clone)]
enum Selections<'c, 't> {
    /// The predicate runs at every column, like any other instruction.
    Evaluated,

    /// The value is the result of [`Lowering::all_columns`], and each selection has its own branch on it.
    Guarded(KernelValue<'c, 't>),

    /// The code only runs if the predicate is true at every column, so each selection takes its true input.
    Proven,
}

impl<'c, 't> From<Option<KernelValue<'c, 't>>> for Selections<'c, 't> {
    fn from(all: Option<KernelValue<'c, 't>>) -> Self {
        all.map_or(Self::Evaluated, Self::Guarded)
    }
}

/// Step of [`Lowering::fragment_rows`] that its caller completes.
pub(super) enum RowStep<'a, 'c, 't> {
    /// Publishes the factor for the running sum.
    Factor(KernelValue<'c, 't>),

    /// Publishes consecutive elements of the update input.
    Fragment {
        /// Column of the first element.
        first: usize,

        /// Elements of the row of the current thread.
        elements: &'a [KernelValue<'c, 't>],
    },

    /// Waits for a handoff that the rows have already published, so that the delayed row sums cannot run before the
    /// publications. This step is absent if no sum is delayed.
    Published,
}

impl<'c, 't> Lowering<'c, 't> {
    /// Emits a proof that the planned predicate is true in every column of the rows of the current warp, for
    /// [`Self::fragment_rows`]. Returns `None` if there is no predicate to prove or if it depends on a projection or a
    /// reduction, which the rows compute later.
    pub(super) fn prove_fragment_rows<Extension: KernelExtension>(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        rows: &Rows,
        inputs: &[(AtomId, KernelValue<'c, 't>)],
    ) -> Result<Option<KernelValue<'c, 't>>, Error> {
        let local_mask = rows.predicate.is_some_and(|mask| {
            let used = rows.required_widths(body, [mask], None);
            rows.products.iter().all(|id| used[id.index()] == 0)
                && !body.instructions().iter().any(|ins| {
                    matches!(
                        ins.operation(),
                        KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Reduce(_)))
                    ) && ins.outputs().iter().any(|id| used[id.index()] != 0)
                })
        });

        if local_mask { self.all_columns(block, body, rows, inputs, self.thread) } else { Ok(None) }
    }

    /// Evaluates dependencies of the factor and all upstream reductions first. A separate warp group can rescale the
    /// sum as soon as the factor is available. Publish each fragment of the update input independently. An ordered
    /// reduction reads the rejoined row in the original order. Reassociation carries the same four partial pairs across
    /// a multiple-of-32 fragment boundary. A seed occupies lane zero of the first pair. Its original addition must not
    /// run a second time.
    ///
    /// If `proven` is true, the code may only run if [`Self::prove_fragment_rows`] returned true. Rows that evaluate no
    /// mask have no branches. Their downstream reductions follow [`RowStep::Published`], because the assembler would
    /// otherwise move the additions ahead of the publications, along with the arithmetic of the last fragment that they
    /// read, and delay the matrix products. Rows that evaluate a mask add each fragment before its publication.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn fragment_rows<Extension: KernelExtension>(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        rows: &Rows,
        inputs: &[(AtomId, KernelValue<'c, 't>)],
        prefix: usize,
        seed: Option<SumSeed>,
        proven: bool,
        mut publish: impl FnMut(&mut DetachedBlock<'c, 't>, RowStep<'_, 'c, 't>) -> Result<(), Error>,
    ) -> Result<Vec<KernelValue<'c, 't>>, Error> {
        let start = RowStart { paired_column: Some(0), row: self.thread, column: None, interleaved: false };
        let predicate = rows.predicate.filter(|_| proven);
        let selections = if proven { Selections::Proven } else { Selections::Evaluated };
        let direct = predicate.map(|id| rows.direct_widths(body, id));
        let widths = direct.as_deref().unwrap_or(&rows.widths);
        let mut values = vec![Vec::new(); widths.len()];
        self.load_row_inputs(block, body, rows, inputs, widths, &mut values, start)?;

        let left = rows.left.unwrap();
        let columns = widths[left.index()];
        let elementwise = rows.required_widths(body, [left], predicate);
        let roots = body
            .instructions()
            .iter()
            .flat_map(|ins| ins.outputs().iter().copied())
            .filter(|id| elementwise[id.index()] == 1)
            .chain(rows.factor)
            .chain(seed.map(|sum| sum.seed));
        let initial = rows.required_widths(body, roots, predicate);
        self.evaluate_rows(block, body, rows, inputs, &initial, &mut values, start, selections)?;
        if let Some(id) = rows.factor {
            publish(block, RowStep::Factor(values[id.index()][0]))?;
        }

        // Accumulate a downstream `F32` sum only if its entire input is available in the row expression.
        // Reductions contributing to the projection stay untouched.
        let mut reductions = Vec::new();
        for instruction in body.instructions() {
            if self.row_reduction == RowReduction::Eight
                && rows.can_reassociate()
                && let KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Reduce(reduce))) =
                    instruction.operation()
                && reduce.kind() == ReductionKind::Sum
                && let [output] = instruction.outputs()
                && let [input] = instruction.inputs()
                && widths[output.index()] == 1
                && initial[output.index()] == 0
                && elementwise[input.index()] == columns
                && body.atoms()[input.index()].r#type().as_array_type().unwrap().data_type() == DataType::F32
            {
                let mut pairs = [None; 4];
                if let Some(sum) = seed.filter(|sum| sum.reduction == *output) {
                    let [value] = values[sum.seed.index()].as_slice() else {
                        return Err(Error::Invalid {
                            message: "the row sum seed must be available before the first fragment".into(),
                        });
                    };
                    let zero = self.literal(block, DataType::F32, 0)?;
                    pairs[0] = Some(self.register_vector(block, &[*value, zero], DataType::F32)?);
                }
                reductions.push((*input, *output, pairs));
            }
        }

        if let Some(sum) = seed
            && !reductions.iter().any(|(_, id, _)| *id == sum.reduction)
        {
            return Err(Error::Invalid {
                message: "the requested seeded reduction is unavailable across the fragments".into(),
            });
        }

        // The two paths of a masked row must not end in the same additions. LLVM would move them behind the join, where
        // each element of the row needs a register move. Only the path without a mask delays them.
        let late = proven || rows.predicate.is_none();
        let mut joined = values.clone();
        for (first, end) in [(0, prefix), (prefix, columns)] {
            let count = end - first;
            let mut local = values.clone();
            let mut needed = elementwise.clone();
            for (row, width) in local.iter_mut().zip(&mut needed) {
                if row.len() == columns {
                    *row = row[first..end].to_vec();
                }

                if !row.is_empty() {
                    *width = 0;
                }

                *width = (*width).min(count);
            }

            let column = Some(self.index(block, first)?);
            let origin = RowStart { paired_column: Some(first), row: self.thread, column, interleaved: false };

            self.evaluate_rows(block, body, rows, inputs, &needed, &mut local, origin, selections)?;

            if !late {
                for (input, _, sums) in &mut reductions {
                    self.accumulate_row_pairs(block, &local[input.index()], count, sums)?;
                }
            }

            publish(block, RowStep::Fragment { first, elements: &local[left.index()] })?;

            for ((result, part), &width) in joined.iter_mut().zip(local).zip(&needed) {
                if width == count || width == 1 && first == 0 {
                    result.extend(part);
                }
            }
        }

        if late && !reductions.is_empty() {
            publish(block, RowStep::Published)?;
            for (input, _, sums) in &mut reductions {
                self.accumulate_row_pairs(block, &joined[input.index()], columns, sums)?;
            }
        }

        for (_, output, sums) in reductions {
            let [a, b, c, d] = sums.map(Option::unwrap);
            let lo = append(block, arith::addf(a, b, self.location)?)?;
            let hi = append(block, arith::addf(c, d, self.location)?)?;
            let pair = append(block, arith::addf(lo, hi, self.location)?)?;
            let mut parts = Vec::new();
            self.unpack_row_pair(block, pair, self.mlir_context.float32_type().as_ref(), &mut parts)?;
            let combined = append(block, arith::addf(parts[0], parts[1], self.location)?)?;
            if let Some(sum) = seed.filter(|sum| sum.reduction == output) {
                // The reduction and any intervening reshapes feed only this one addition. Mark both roots as ready so
                // the ordinary lowering cannot add the seed again.
                joined[sum.update.index()] = vec![combined];
                joined[output.index()] = vec![combined];
            } else {
                let zero = self.literal(block, DataType::F32, reduction_identity(ReductionKind::Sum, DataType::F32))?;
                joined[output.index()] = vec![append(block, arith::addf(zero, combined, self.location)?)?];
            }
        }

        let mut remaining = widths.to_vec();
        for (row, width) in joined.iter().zip(&mut remaining) {
            if !row.is_empty() {
                if *width != 0 && row.len() != *width {
                    return Err(Error::Invalid { message: "fragment length differs from the planned row".into() });
                }
                *width = 0;
            }
        }

        self.evaluate_rows(block, body, rows, inputs, &remaining, &mut joined, start, selections)?;
        Ok(rows.updates.iter().map(|id| joined[id.index()][0]).collect())
    }

    /// Adds consecutive pairs of `row` to four partial sums in turn. The number of elements must be `columns`, which is
    /// a multiple of eight, so that consecutive calls continue with the first sum.
    fn accumulate_row_pairs(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        row: &[KernelValue<'c, 't>],
        columns: usize,
        sums: &mut [Option<KernelValue<'c, 't>>; 4],
    ) -> Result<(), Error> {
        if row.len() != columns {
            return Err(Error::Invalid { message: "a partial sum requires every element of its columns".into() });
        }

        for (i, pair) in row.as_chunks::<2>().0.iter().enumerate() {
            let vector = self.register_vector(block, pair, DataType::F32)?;
            let sum = &mut sums[i % 4];
            *sum = Some(match *sum {
                None => vector,
                Some(value) => append(block, arith::addf(value, vector, self.location)?)?,
            });
        }

        Ok(())
    }

    /// Computes the current thread's complete row for one iteration and returns the results in registers.
    ///
    /// Only the computation threads may call this function. Both paths of a
    /// selection share the row arithmetic in `block`. Only the predicate needs a separate fallback block. The caller
    /// packs the completed rows for the next product and replaces the loop state only after all readers have finished.
    ///
    /// # Parameters
    ///
    ///   - `block`: Block that receives the instructions.
    ///   - `body`: Loop body from which `rows` was planned.
    ///   - `rows`: Plan for the row arithmetic.
    ///   - `row`: Logical row for staged elements, indices and mask predicates.
    ///   - `inputs`: Value of each source atom. A source of width one supplies its element. A projection supplies a
    ///     vector that holds the rows of all projections one after another. Any other tile supplies its byte address in
    ///     shared memory.
    ///   - `project`: Emits a late wait for the projections and returns the same vector, or returns `None` if `inputs`
    ///     already contains it. The staged tiles load before it runs, so their loads can overlap the projections.
    pub(super) fn compute_rows<Extension: KernelExtension>(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        rows: &Rows,
        row: KernelValue<'c, 't>,
        mut inputs: Vec<(AtomId, KernelValue<'c, 't>)>,
        project: impl FnOnce(&mut DetachedBlock<'c, 't>) -> Result<Option<KernelValue<'c, 't>>, Error>,
    ) -> Result<RowValues<'c, 't>, Error> {
        let start = RowStart { paired_column: None, row, column: None, interleaved: false };
        let all = self.all_columns(block, body, rows, &inputs, start.row)?;
        let mut values = vec![Vec::new(); rows.widths.len()];
        let direct = rows.predicate.zip(all).map(|(predicate, _)| rows.direct_widths(body, predicate));
        let widths = direct.as_deref().unwrap_or(&rows.widths);

        self.load_row_inputs(block, body, rows, &inputs, widths, &mut values, start)?;
        if let Some(projections) = project(block)? {
            // Keep the packed vectors among the inputs. A fallback block may need a projection that the direct path
            // omits, and it extracts the elements from the same vector.
            let offset = inputs.len();
            inputs.extend(rows.products.iter().map(|&id| (id, projections)));
            self.load_row_inputs(block, body, rows, &inputs[offset..], widths, &mut values, start)?;
        }

        self.evaluate_rows(block, body, rows, &inputs, widths, &mut values, start, all.into())?;

        let data_type = |id: AtomId| body.atoms()[id.index()].r#type().as_array_type().unwrap().data_type();
        let mut pack = |id: AtomId| {
            let row = &values[id.index()];
            if row.len() == 1 { Ok(row[0]) } else { self.register_vector(block, row, data_type(id)) }
        };
        let left = rows.left.map(&mut pack).transpose()?;
        let stores = rows.stores.iter().map(|&id| pack(id)).collect::<Result<_, _>>()?;
        let factor = rows.factor.map(|id| values[id.index()][0]);
        let updates = rows.updates.iter().map(|id| values[id.index()][0]).collect();

        Ok(RowValues { left, factor, updates, stores })
    }

    /// Computes the columns of one row that the calling thread owns in the registers of a WGMMA product.
    ///
    /// Every thread of the warp must call this function, because reductions exchange values between the four threads
    /// that share a row.
    ///
    /// # Parameters
    ///
    ///   - `block`: Block that receives the instructions.
    ///   - `body`: Loop body from which `rows` was planned.
    ///   - `rows`: Plan that satisfies [`Rows::supports_fragments`] and has at most one projection.
    ///   - `row`: Logical row.
    ///   - `column`: First column that the thread owns, which is twice its position among the four threads.
    ///   - `inputs`: Value of each source atom except the projection, as in [`Self::compute_rows`].
    ///   - `projection`: Owned columns of the projection. Empty if the rows do not read one.
    pub(super) fn compute_fragment<Extension: KernelExtension>(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        rows: &Rows,
        row: KernelValue<'c, 't>,
        column: KernelValue<'c, 't>,
        inputs: &[(AtomId, KernelValue<'c, 't>)],
        projection: &[KernelValue<'c, 't>],
    ) -> Result<RowFragment<'c, 't>, Error> {
        debug_assert!(rows.supports_fragments(body) && rows.products.len() <= 1);
        let start = RowStart { paired_column: None, row, column: Some(column), interleaved: true };
        let widths = rows.fragment_widths();
        let mut values = vec![Vec::new(); widths.len()];
        if let Some(id) = rows.products.first() {
            values[id.index()] = projection.to_vec();
        }

        // The threads of a warp own different columns, so the predicate is evaluated for each of them without a vote.
        self.load_row_inputs(block, body, rows, inputs, &widths, &mut values, start)?;
        self.evaluate_rows(block, body, rows, inputs, &widths, &mut values, start, Selections::Evaluated)?;

        Ok(RowFragment {
            left: rows.left.map(|id| values[id.index()].clone()).unwrap_or_default(),
            factor: rows.factor.map(|id| values[id.index()][0]),
            updates: rows.updates.iter().map(|id| values[id.index()][0]).collect(),
            stores: rows.stores.iter().map(|id| values[id.index()].clone()).collect(),
        })
    }

    /// Computes the two transformed tiles of the whole-product schedule and writes three tiles to shared memory.
    ///
    /// The first block of the cluster calls this function on its 128 threads after both projections complete. Thread
    /// `t` computes row `t` of `X = stores[0]` and `Y = stores[1]`, reading the two projections in strips of [`STRIP`]
    /// columns so that it never needs both complete rows in registers. Each `BF16` tile has 128 rows and 128 columns,
    /// occupies 32,768 bytes and uses the 32-byte swizzle of [`Lowering::swizzled_index`].
    ///
    /// ```text
    ///   first block                              second block, cluster rank 1
    ///   ┌────────────────────────────┐           ┌────────────────────────────┐ `peer`
    ///   │ thread `t`                 │──────────▶│ `X[t, c]` at row t, col c  │
    ///   │ computes `X[t, c]`         │           ├────────────────────────────┤ `peer` + 32,768
    ///   │ and `Y[t, c]`              │──────────▶│ `Y[t, c]` at row t, col c  │
    ///   └─────────────┬──────────────┘           └────────────────────────────┘
    ///                 ▼                            left-hand side inputs of the
    ///   ┌────────────────────────────┐             updates of the two sums
    ///   │ `X[t, c]` at row c, col t  │
    ///   └────────────────────────────┘ `transpose`
    ///     left-hand side input of the reduced product
    /// ```
    ///
    /// The caller fences the stores and publishes all three tiles together with one cluster barrier.
    ///
    /// # Parameters
    ///
    ///   - `block`: Block that receives the instructions.
    ///   - `body`: Loop body from which `rows` was planned.
    ///   - `rows`: Plan that satisfies [`Rows::supports_strips`] for `BF16`.
    ///   - `inputs`: Value of each source atom except the projections, as in [`Lowering::compute_rows`].
    ///   - `lane`: Tensor memory address of the first projection's first column in the rows of the current warp.
    ///     The second projection starts 128 columns later.
    ///   - `transpose`: Byte address of the transposed tile in the shared memory of this block.
    ///   - `peer`: Byte address of the first row-ordered tile. The function maps this address into the shared memory
    ///     of the second block.
    pub(super) fn publish_product_rows<Extension: KernelExtension>(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        rows: &Rows,
        inputs: &[(AtomId, KernelValue<'c, 't>)],
        lane: KernelValue<'c, 't>,
        transpose: KernelValue<'c, 't>,
        peer: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        debug_assert!(rows.supports_strips(body, DataType::BF16));
        let widths = rows.widths.iter().map(|&width| width.min(STRIP)).collect::<Vec<_>>();
        let rank = self.integer(block, 32, 1)?;
        let remote = self.mlir_context.llvm_pointer_type(7)?;
        let location = self.location;

        for first in (0..128).step_by(STRIP) {
            let column = Some(self.index(block, first)?);
            let start = RowStart { paired_column: None, row: self.thread, column, interleaved: false };
            let mut values = vec![Vec::new(); widths.len()];
            self.load_row_inputs(block, body, rows, inputs, &widths, &mut values, start)?;
            self.load_projections(block, rows, lane, |i| i * 128, first, &widths, &mut values)?;
            self.evaluate_rows(block, body, rows, inputs, &widths, &mut values, start, Selections::Evaluated)?;

            // The swizzle preserves each aligned 16-byte sector, so eight consecutive `BF16` columns need one store. In
            // the transposed tile adjacent threads instead write neighboring elements of the same row, so each element
            // needs its own store.
            for (position, id) in rows.stores.iter().enumerate() {
                let base = self.add_offset(block, peer, position * 128 * 128 * 2)?;
                for (sector, elements) in values[id.index()].as_chunks::<8>().0.iter().enumerate() {
                    let column = self.index(block, first + sector * 8)?;
                    let pointer = self.product_input_pointer(block, base, self.thread, column)?;
                    let pointer =
                        append(block, nvvm::mapa(&[pointer, rank], &[remote.as_ref()], &[], false, location)?)?;
                    let vector = self.register_vector(block, elements, DataType::BF16)?;
                    block.append_operation(llvm::store(vector, pointer, Some(16), false, location)?)?;
                }
            }

            for (column, &value) in values[rows.stores[0].index()].iter().enumerate() {
                let row = self.index(block, first + column)?;
                let pointer = self.product_input_pointer(block, transpose, row, self.thread)?;
                block.append_operation(llvm::store(value, pointer, Some(2), false, location)?)?;
            }
        }

        Ok(())
    }

    /// Computes this block's half of the two transformed tiles of the split-product schedule.
    ///
    /// Each block calls this function on the 256 threads of warps 0 to 7. For projections with 128 rows, a block
    /// holds 64 rows and a thread owns 32 columns of one row. Row `r` of the block is row `64 * rank + r` of the tiles.
    ///
    /// ```text
    ///                columns 0..32   columns 32..64   columns 64..96   columns 96..128
    ///              ┌───────────────┬────────────────┬────────────────┬────────────────┐
    ///   rows 0..32 │ warp 0        │ warp 4         │ warp 2         │ warp 6         │
    ///              ├───────────────┼────────────────┼────────────────┼────────────────┤
    ///  rows 32..64 │ warp 1        │ warp 5         │ warp 3         │ warp 7         │
    ///              └───────────────┴────────────────┴────────────────┴────────────────┘
    ///                tensor memory rows 0..64         tensor memory rows 64..128
    /// ```
    ///
    /// Tensor memory holds the two halves of the columns in different rows. Warps `w` and `w + 4` read the same tensor
    /// memory rows at different columns.
    ///
    /// Without block scales, `first` and `second` each receive a tile of 64 rows and 128 columns as two swizzled panels
    /// of 64 columns. These tiles are the left-hand side inputs of the two sums. The reduced product contracts over the
    /// rows of the first tile, so each block needs all 128 rows of half of its columns in `exchange`. Block 0 needs
    /// columns 0 to 63 and block 1 needs columns 64 to 127. This function writes only the quadrant that the block
    /// already owns. The caller copies the other quadrant from the peer. With block scales the exchange tile needs a
    /// separate encoding along the other axis, so [`Lowering::publish_scaled_rows`] encodes the transposed rows and
    /// stores each of them directly in the block that needs it.
    ///
    /// For projections with 256 rows, each block holds 128 rows. The first four warps own columns 0 to 63 of
    /// every row and the other four own columns 64 to 127. Each warp group packs its half into 32 tensor memory
    /// columns, reusing the space of the projection that it just read. Only the input of the reduced product
    /// needs shared memory. One group stores its quadrant in `exchange`, the other in `first` for the peer copy.
    ///
    /// The caller fences the stores, joins the 256 threads and signals the thread that issues the products.
    ///
    /// # Parameters
    ///
    ///   - `block`: Block that receives the instructions.
    ///   - `body`: Loop body from which `rows` was planned.
    ///   - `rows`: Plan that satisfies [`Rows::supports_strips`] for the element type of the stored tiles.
    ///   - `inputs`: Value of each source atom except the projections, as in [`Lowering::compute_rows`].
    ///   - `lane`: Tensor memory address of column zero in the rows of the current warp.
    ///   - `projections`: Physical starting columns in projection order.
    ///   - `rank`: Cluster rank of the current block as a 32-bit integer.
    ///   - `first`: Byte address of the first half tile or the outgoing quadrant for 256 rows.
    ///   - `second`: Byte address of the second half tile. Unused for 256 rows.
    ///   - `exchange`: Byte address of the tile that the reduced product reads.
    ///   - `early`: Iteration and phase when the second store can precede the second projection.
    ///     The caller waits only for the first projection in this case and for both otherwise.
    ///   - `reuse`: Whether the second projection can finish before the preceding reduction. In that
    ///     case the row warps must acquire the preceding reduction before reusing `exchange`.
    ///   - `scales`: Byte addresses of the block scales of `first`, `second` and `exchange`, if the products use them.
    ///     The stored tiles are then `F32` and this function quantizes them.
    ///   - `fragment_columns`: Columns each group takes per stage when publishing tensor and shared rows separately.
    ///   - `fragment_join`: Where to join the readers of the second projection before destructive packing.
    ///   - `barriers`: Joins and completion barriers for early publication and the second projection.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn publish_split_product_rows<Extension: KernelExtension>(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        rows: &Rows,
        inputs: &[(AtomId, KernelValue<'c, 't>)],
        lane: KernelValue<'c, 't>,
        projections: [usize; 2],
        rank: KernelValue<'c, 't>,
        first: KernelValue<'c, 't>,
        second: KernelValue<'c, 't>,
        exchange: KernelValue<'c, 't>,
        early: Option<(KernelValue<'c, 't>, KernelValue<'c, 't>)>,
        reuse: bool,
        scales: Option<[KernelValue<'c, 't>; 3]>,
        fragment_columns: Option<usize>,
        fragment_join: FragmentJoin,
        barriers: &SplitProductBarriers<'_, 'c, 't>,
    ) -> Result<(), Error> {
        let data_type = body.atoms()[rows.stores[0].index()].r#type().as_array_type().unwrap().data_type();
        debug_assert!(rows.supports_strips(body, data_type));
        debug_assert_eq!(scales.is_some(), data_type == DataType::F32);
        debug_assert!(early.is_none() || (scales.is_none() && rows.supports_early_store(body)));

        // The two warp groups split the columns of each projection in each tensor memory row.
        let height = rows.height / 2;
        let width = height / 2;
        let wide = height == 128;

        let location = self.location;
        let word = self.mlir_context.signless_integer_type(32);
        let threads = self.integer(block, 32, 128)?;
        let columns = self.integer(block, 32, fragment_columns.unwrap_or(width) as u64)?;
        let half = self.integer(block, 32, MATRIX_COLUMNS as u64)?;
        let thread = append(block, arith::index_castui(self.thread, word, location)?)?;
        let warp_group = append(block, arith::divui(thread, threads, location)?)?;
        let start = append(block, arith::muli(warp_group, columns, location)?)?;
        let source = append(block, arith::addi(lane, start, location)?)?;
        let leader_thread = thread;
        let thread = append(block, arith::remui(thread, threads, location)?)?;
        let (group, row, column) = if wide {
            (warp_group, self.row_major_index(block, rank, threads, thread)?, start)
        } else {
            let group = append(block, arith::divui(thread, half, location)?)?;
            let within = append(block, arith::remui(thread, half, location)?)?;
            let row = self.row_major_index(block, rank, half, within)?;
            (group, row, self.row_major_index(block, group, half, start)?)
        };
        let logical = append(block, arith::index_castui(row, self.mlir_context.index_type(), location)?)?;

        // Prove the predicate for the complete rows once per warp. On partial tiles, where the proof fails, each
        // fallback evaluates only the columns that the thread owns.
        let proof = self.all_columns(block, body, rows, inputs, logical)?;
        let mut all = proof;
        if rows.masks_projection() && all.is_none() {
            // Bounds are only a shortcut. An unbounded index expression always takes the path that checks every owned
            // column before fetching the shift.
            all = Some(self.integer(block, 1, 0)?);
        }

        let direct = rows.predicate.zip(all).map(|(predicate, _)| rows.direct_widths(body, predicate));
        let widths = direct.as_deref().unwrap_or(&rows.widths);
        let strip = fragment_columns.unwrap_or(if wide { STRIP } else { width });
        let mut widths = widths.iter().map(|&needed| needed.min(strip)).collect::<Vec<_>>();

        // A projection used only by the predicate still needs to be in registers for the fallback.
        for id in &rows.products {
            widths[id.index()] = strip;
        }

        // Finish each strip before loading the next one to limit register pressure. Keep the values
        // shared by the two publications in full precision.
        let column = append(block, arith::index_castui(column, self.mlir_context.index_type(), location)?)?;
        let mut strips = vec![vec![Vec::new(); widths.len()]; width / strip];

        let origin = |block: &mut DetachedBlock<'c, 't>, first: usize| -> Result<_, Error> {
            let column = if first == 0 {
                column
            } else {
                let step = self.index(block, first)?;
                append(block, arith::addi(column, step, location)?)?
            };
            Ok(RowStart { paired_column: None, row: logical, column: Some(column), interleaved: false })
        };

        let evaluate = |block: &mut DetachedBlock<'c, 't>,
                        widths: &[usize],
                        values: &mut [Vec<KernelValue<'c, 't>>],
                        first: usize,
                        loaded: bool,
                        selections: Selections<'c, 't>| {
            let origin = origin(block, first)?;
            self.load_row_inputs(block, body, rows, inputs, widths, values, origin)?;

            if !loaded {
                self.load_projections(block, rows, source, |i| projections[i], first, widths, values)?;
            }

            self.evaluate_rows(block, body, rows, inputs, widths, values, origin, selections)
        };

        if let Some(scales) = scales {
            let values = &mut strips[0];
            evaluate(block, &widths, values, 0, false, all.into())?;
            let rows = [&values[rows.stores[0].index()][..], &values[rows.stores[1].index()][..]];
            return self.publish_scaled_rows(block, group, logical, column, rows, [first, second, exchange], scales);
        }

        // The swizzle XORs the index of each 16-byte sector with the address bits starting at bit seven. The pattern
        // repeats every eight rows for both row widths. A quadrant starts at a multiple of 64 rows in the source and
        // exchange tiles, so its sectors have the same order in both and the offset within a row can be shared.
        let element_bytes = data_type.bit_width() / 8;
        let row_bytes = MATRIX_COLUMNS * element_bytes;
        let elements = 16 / element_bytes;
        let local = append(block, arith::cmpi(group, rank, IntegerComparisonPredicate::Equal, location)?)?;
        let mask = self.integer(block, 32, (row_bytes - 16) as u64)?;
        let shift = self.integer(block, 32, 3)?;
        let bytes = self.integer(block, 32, row_bytes as u64)?;
        let base = append(block, arith::muli(thread, bytes, location)?)?;
        let swizzle = append(block, arith::shrui(base, shift, location)?)?;
        let swizzle = append(block, arith::andi(swizzle, mask, location)?)?;
        let swizzle = if wide {
            swizzle
        } else {
            let size = self.integer(block, 32, element_bytes as u64)?;
            let displacement = append(block, arith::muli(start, size, location)?)?;
            append(block, arith::xori(swizzle, displacement, location)?)?
        };
        let offset = append(block, arith::addi(base, swizzle, location)?)?;
        let target = self.row_major_index(block, row, bytes, swizzle)?;

        let initial = early.map(|_| {
            // Compute everything the second store needs in the first pass. A zero width tells the second pass to reuse
            // the value already computed for that strip.
            let mut initial = rows.required_widths(body, [rows.stores[1]], None);
            for (required, remaining) in initial.iter_mut().zip(&mut widths) {
                if *required != 0 {
                    *required = take(remaining);
                }
            }

            initial
        });

        if let Some(fragment) = fragment_columns {
            // Each warpgroup takes half a stage. The two stages cover all 128 source columns and pack into the first
            // 64. This preserves the logical column of every unrounded value.
            let (iteration, phase) = early.unwrap();
            let stage_columns = fragment * 2;
            let zero = self.integer(block, 32, 0)?;
            let one = self.integer(block, 32, 1)?;
            let previous =
                append(block, arith::cmpi(iteration, zero, IntegerComparisonPredicate::NotEqual, location)?)?;
            let alternate = append(block, arith::xori(phase, one, location)?)?;
            let leader = append(block, arith::cmpi(leader_thread, zero, IntegerComparisonPredicate::Equal, location)?)?;
            let initial = initial.as_ref().unwrap();
            let packed_width = self.integer(block, 32, (fragment / 2) as u64)?;
            let destination = self.row_major_index(block, warp_group, packed_width, lane)?;

            let store_packed =
                |block: &mut DetachedBlock<'c, 't>, projection: usize, stage: usize, values: &[KernelValue<'c, 't>]| {
                    let result_type = self.tmem_words(fragment / 2)?;
                    let source = self.register_vector(block, values, DataType::BF16)?;
                    let packed = append(block, vector::bit_cast(BitCastArguments { source, result_type }, location)?)?;
                    self.tmem_store_vector(block, destination, projections[projection] + stage * fragment, packed)
                };

            let store_shared = |block: &mut DetachedBlock<'c, 't>,
                                base: KernelValue<'c, 't>,
                                values: &[KernelValue<'c, 't>]|
             -> Result<(), Error> {
                for (sector, values) in values.as_chunks::<8>().0.iter().enumerate() {
                    let sector = self.integer(block, 32, (sector * 16) as u64)?;
                    let address = append(block, arith::xori(base, sector, location)?)?;
                    let pointer = self.shared_pointer_at(block, address)?;
                    let vector = self.register_vector(block, values, DataType::BF16)?;
                    block.append_operation(llvm::store(vector, pointer, Some(16), false, location)?)?;
                }
                Ok(())
            };

            let join_readers = |block: &mut DetachedBlock<'c, 't>| {
                self.tmem_fence(block, Tcgen05FenceKind::Before)?;
                self.join_split_product_rows(block, barriers, None)
            };

            // Complete the tensor accesses before joining the full warp. The first lane then publishes all lanes'
            // accesses, just as the first row thread does after a cross-group join.
            let signal_warp = |block: &mut DetachedBlock<'c, 't>, signal| {
                self.tmem_fence(block, Tcgen05FenceKind::Before)?;
                let lanes = self.integer(block, 32, u64::from(u32::MAX))?;
                block.append_operation(nvvm::bar_warp_sync(&[lanes], &[], &[], false, location)?)?;
                let mask = self.integer(block, 32, 31)?;
                let lane = append(block, arith::andi(thread, mask, location)?)?;
                let first_lane = append(block, arith::cmpi(lane, zero, IntegerComparisonPredicate::Equal, location)?)?;
                self.when(block, first_lane, |block| self.signal_leader(block, barriers, signal))
            };

            // The entire visit, with each load, publication and store.
            let publish = |block: &mut DetachedBlock<'c, 't>,
                           strips: &mut [Vec<Vec<KernelValue<'c, 't>>>],
                           selections: Selections<'c, 't>|
             -> Result<(), Error> {
                // The reduction can replace the upper source columns as soon as every reader has both stages in
                // registers. No thread may pack over another group's unread columns.
                for (stage, values) in strips.iter_mut().enumerate() {
                    self.load_projections(
                        block,
                        rows,
                        source,
                        |i| projections[i],
                        stage * stage_columns,
                        initial,
                        values,
                    )?;
                }

                if barriers.release_by_warp() {
                    // All lanes of a warp have the same visit number. The first visit has no preceding reduction.
                    self.when(block, previous, |block| signal_warp(block, READERS_DONE))?;
                } else {
                    join_readers(block)?;
                    let issue = append(block, arith::andi(previous, leader, location)?)?;
                    self.when(block, issue, |block| self.signal_leader(block, barriers, READERS_DONE))?;
                }

                if rows.masks_projection() && !matches!(selections, Selections::Proven) {
                    // Keep both fragments in registers across a single optional branch. Only the fallback evaluates
                    // individual comparisons. No shift has been loaded yet.
                    let projection = rows.products[0].index();
                    let all = all.unwrap();
                    let mut direct = self.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
                    let original =
                        strips.iter().flat_map(|values| values[projection].iter().copied()).collect::<Vec<_>>();
                    direct.append_operation(scf::r#yield(&original, location)?)?;

                    let mut fallback = self.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
                    let mut needed = rows.required_widths(body, [rows.predicate.unwrap()], None);
                    for width in &mut needed {
                        *width = (*width).min(fragment);
                    }

                    let hidden = self.literal(&mut fallback, DataType::F32, u64::from(f32::NEG_INFINITY.to_bits()))?;
                    let mut result = Vec::with_capacity(original.len());
                    for (stage, values) in strips.iter().enumerate() {
                        let first = origin(&mut fallback, stage * stage_columns)?;
                        let mut local = vec![Vec::new(); needed.len()];
                        self.load_row_inputs(&mut fallback, body, rows, inputs, &needed, &mut local, first)?;
                        self.evaluate_rows(
                            &mut fallback,
                            body,
                            rows,
                            inputs,
                            &needed,
                            &mut local,
                            first,
                            Selections::Evaluated,
                        )?;
                        let mask = &local[rows.predicate.unwrap().index()];
                        for (&condition, &value) in mask.iter().zip(&values[projection]) {
                            result.push(append(&mut fallback, arith::select(condition, value, hidden, location)?)?);
                        }
                    }

                    fallback.append_operation(scf::r#yield(&result, location)?)?;

                    let types = vec![hidden.r#type()?; original.len()];
                    let branch = block.append_operation(scf::r#if(
                        all,
                        &types,
                        direct.try_into()?,
                        Some(fallback.try_into()?),
                        location,
                    )?)?;

                    for (i, value) in strips.iter_mut().flat_map(|values| &mut values[projection]).enumerate() {
                        *value = branch.result(i)?.as_ref();
                    }
                }

                // Both fragments are resident. With a shared join, evaluate them together so the second fragment's
                // arithmetic can overlap the first one's before the reader barrier and the destructive stores.
                let shared_join = fragment_join == FragmentJoin::Shared;
                if shared_join {
                    for (stage, values) in strips.iter_mut().enumerate() {
                        evaluate(block, initial, values, stage * stage_columns, true, selections)?;
                    }
                }

                for (stage, values) in strips.iter_mut().enumerate() {
                    if !shared_join {
                        evaluate(block, initial, values, stage * stage_columns, true, selections)?;
                    }

                    if barriers.release_by_warp() && stage == 0 {
                        join_readers(block)?;
                    }

                    store_packed(block, 0, stage, &values[rows.stores[1].index()])?;
                }

                self.tmem_complete(block, Tcgen05WaitKind::Store)?;

                // A shared join orders both the first publication and every read that either late store can replace.
                // The issuer must be able to finish the second projection without this publication.
                if shared_join {
                    self.acquire_split_product(block, barriers, Completion::Projected(1), phase)?;
                    self.load_projections(block, rows, source, |i| projections[i], 0, &widths, &mut strips[0])?;
                }

                join_readers(block)?;

                self.when(block, leader, |block| {
                    if let Some(signal) = barriers.early_release() {
                        self.integer_intrinsic(block, "llvm.nvvm.mbarrier.arrive.shared", &[signal], 64)?;
                    }
                    self.signal_leader(block, barriers, Completion::Transformed)
                })?;

                if !shared_join {
                    self.acquire_split_product(block, barriers, Completion::Projected(1), phase)?;
                }

                if let Some(completion) = barriers.late_rows() {
                    self.wait_cluster_barrier(block, completion, phase)?;
                }

                // A stage is one quadrant of the reduction input. Both groups write adjacent fragments of the same row.
                // XOR the group offset into the existing 128-byte swizzle.
                let bytes = self.integer(block, 32, (fragment * 2) as u64)?;
                let part = append(block, arith::muli(warp_group, bytes, location)?)?;
                let keep = append(block, arith::xori(target, part, location)?)?;
                let keep = append(block, arith::addi(exchange, keep, location)?)?;
                let send = append(block, arith::xori(offset, part, location)?)?;
                let send = append(block, arith::addi(first, send, location)?)?;
                let first_rank = append(block, arith::cmpi(rank, zero, IntegerComparisonPredicate::Equal, location)?)?;
                let second_rank = append(block, arith::cmpi(rank, one, IntegerComparisonPredicate::Equal, location)?)?;
                for (stage, values) in strips.iter_mut().enumerate() {
                    let first = stage * stage_columns;
                    if fragment_join == FragmentJoin::AfterEvaluation {
                        evaluate(block, &widths, values, first, false, selections)?;
                    } else if !shared_join || stage != 0 {
                        self.load_projections(block, rows, source, |i| projections[i], first, &widths, values)?;
                    }

                    if !shared_join {
                        if stage != 0 {
                            self.tmem_complete(block, Tcgen05WaitKind::Store)?;
                        }
                        join_readers(block)?;
                    }

                    if fragment_join != FragmentJoin::AfterEvaluation {
                        evaluate(block, &widths, values, first, true, selections)?;
                    }

                    if stage == 0 {
                        self.when(block, previous, |block| {
                            self.acquire_split_product(block, barriers, Completion::Reduced, alternate)
                        })?;
                    }

                    let update = &values[rows.stores[0].index()];
                    store_packed(block, 1, stage, update)?;
                    let keep_here = if stage == 0 { first_rank } else { second_rank };
                    self.when(block, keep_here, |block| store_shared(block, keep, update))?;
                }

                // The local matrix product consumes only tensor memory. One lane per warp publishes its stores without
                // waiting for the outgoing shared buffer.
                self.tmem_complete(block, Tcgen05WaitKind::Store)?;
                signal_warp(block, Completion::Partial(1))?;

                // The second block's previous send is acquired through the reduction. Its peer needs a separate
                // acknowledgment from the relay before writing the same bytes.
                let wait = append(block, arith::andi(previous, first_rank, location)?)?;
                self.when(block, wait, |block| {
                    self.wait_cluster_barrier(block, barriers.completion(SOURCE_RELEASED), alternate)
                })?;

                let [left, right] = &*strips else { unreachable!() };
                let update = rows.stores[0].index();
                self.when(block, first_rank, |block| store_shared(block, send, &right[update]))?;
                self.when(block, second_rank, |block| store_shared(block, send, &left[update]))
            };

            let Some(proof) = proof else { return publish(block, &mut strips, all.into()) };

            // Give the complete visit its own path when no column is masked, so that it contains no branch between the
            // two projections. The branch directly follows the vote, because the assembler otherwise treats the joins
            // of the two paths as possibly divergent. Both paths have the same handoffs. In the other path the proof is
            // known to be false, which removes the guards of its selections.
            let mut direct = self.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
            publish(&mut direct, &mut strips.clone(), Selections::Proven)?;

            // LLVM would otherwise merge the last shared stores of both paths and repack each of their elements.
            self.inline_assembly(&mut direct, "", "=r,~{memory}", &[], word.as_ref())?;
            direct.append_operation(scf::r#yield(&[], location)?)?;
            let mut fallback = self.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
            publish(&mut fallback, &mut strips, Selections::Guarded(proof))?;
            fallback.append_operation(scf::r#yield(&[], location)?)?;
            let (direct, fallback) = (direct.try_into()?, fallback.try_into()?);
            block.append_operation(scf::r#if(proof, &[], direct, Some(fallback), location)?)?;
            return Ok(());
        }

        let mut publish = |block: &mut DetachedBlock<'c, 't>, widths: &[usize]| -> Result<(), Error> {
            // With both projections advanced, the reduction may overwrite the upper half of the first projection as
            // soon as both blocks have read it. Acquire the full row before evaluating the strips so the reduction can
            // overlap that computation.
            let release = wide && reuse && widths[rows.stores[1].index()] != 0;
            if release {
                let vector = self.tmem_load_vector(block, source, projections[0], width)?;
                self.tmem_fence(block, Tcgen05FenceKind::Before)?;
                self.join_split_product_rows(block, barriers, None)?;
                let (iteration, _) = early.unwrap();
                let zero = self.integer(block, 32, 0)?;
                let active =
                    append(block, arith::cmpi(iteration, zero, IntegerComparisonPredicate::NotEqual, location)?)?;
                let first = self.index(block, 0)?;
                let leader =
                    append(block, arith::cmpi(self.thread, first, IntegerComparisonPredicate::Equal, location)?)?;
                let issue = append(block, arith::andi(active, leader, location)?)?;
                self.when(block, issue, |block| self.signal_leader(block, barriers, READERS_DONE))?;

                let element = self.mlir_context.float32_type().as_ref();
                for column in 0..width {
                    let index = self.integer(block, 32, column as u64)?;
                    let value = append(block, llvm::extract_element(vector, index, element, location)?)?;
                    strips[column / strip][rows.products[0].index()].push(value);
                }
            }

            for (i, values) in strips.iter_mut().enumerate() {
                evaluate(block, widths, values, i * strip, release, all.into())?;
            }

            if wide {
                // Both groups write the lower half. Join after completing the reads so the high group cannot destroy
                // a live input of the low group. The first publication already joined before it released the upper
                // columns to the reduction.
                if reuse && !release {
                    self.tmem_fence(block, Tcgen05FenceKind::Before)?;
                    self.join_split_product_rows(block, barriers, None)?;
                }

                let packed_offset = if reuse { 0 } else { PACKED_OFFSET };
                let columns = self.integer(block, 32, (width / 2) as u64)?;
                let destination = self.row_major_index(block, warp_group, columns, lane)?;
                let result_type = self.tmem_words(width / 2)?;
                for (position, id) in rows.stores.iter().enumerate() {
                    if widths[id.index()] == 0 {
                        continue;
                    }

                    // The first projection feeds the second store, and the second projection feeds the first.
                    let row = strips.iter().flat_map(|values| values[id.index()].iter().copied()).collect::<Vec<_>>();
                    let source = self.register_vector(block, &row, DataType::BF16)?;
                    let packed = append(block, vector::bit_cast(BitCastArguments { source, result_type }, location)?)?;
                    self.tmem_store_vector(block, destination, projections[1 - position] + packed_offset, packed)?;
                    if position == 0 {
                        let send = append(block, arith::addi(first, offset, location)?)?;
                        let keep = append(block, arith::addi(exchange, target, location)?)?;
                        let base = append(block, arith::select(local, keep, send, location)?)?;
                        for (sector, values) in row.as_chunks::<8>().0.iter().enumerate() {
                            let sector = self.integer(block, 32, (sector * 16) as u64)?;
                            let address = append(block, arith::xori(base, sector, location)?)?;
                            let pointer = self.shared_pointer_at(block, address)?;
                            let vector = self.register_vector(block, values, DataType::BF16)?;
                            block.append_operation(llvm::store(vector, pointer, Some(16), false, location)?)?;
                        }
                    }
                }

                return self.tmem_complete(block, Tcgen05WaitKind::Store);
            }

            let values = &strips[0];
            let mut direct = self.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
            for column in (0..width).step_by(elements) {
                let sector = self.integer(block, 32, (column * element_bytes) as u64)?;
                let index = append(block, arith::xori(offset, sector, location)?)?;
                for (position, base) in [first, second].into_iter().enumerate() {
                    let id = rows.stores[position];
                    if widths[id.index()] == 0 {
                        continue;
                    }

                    let sector_values = &values[id.index()][column..column + elements];
                    let vector = self.register_vector(block, sector_values, data_type)?;
                    let address = append(block, arith::addi(base, index, location)?)?;
                    let pointer = self.shared_pointer_at(block, address)?;
                    block.append_operation(llvm::store(vector, pointer, Some(16), false, location)?)?;
                    if position == 0 {
                        let index = append(block, arith::xori(target, sector, location)?)?;
                        let address = append(block, arith::addi(exchange, index, location)?)?;
                        let pointer = self.shared_pointer_at(block, address)?;
                        direct.append_operation(llvm::store(vector, pointer, Some(16), false, location)?)?;
                    }
                }
            }

            if widths[rows.stores[0].index()] != 0 {
                direct.append_operation(scf::r#yield(&[], location)?)?;
                block.append_operation(scf::r#if(local, &[], direct.try_into()?, None, location)?)?;
            }

            Ok(())
        };

        if let Some((iteration, phase)) = early {
            publish(block, initial.as_ref().unwrap())?;

            // With 256 rows the first update reads the packed projection directly from tensor memory.
            // Only the second publication also writes shared memory for the exchange between blocks.
            if wide {
                self.tmem_fence(block, Tcgen05FenceKind::Before)?;
                self.join_split_product_rows(block, barriers, None)?;
            } else {
                self.join_split_product_rows(block, barriers, Some(SharedSpace::Cta))?;
            }

            let zero = self.index(block, 0)?;
            let leader = append(block, arith::cmpi(self.thread, zero, IntegerComparisonPredicate::Equal, location)?)?;
            self.when(block, leader, |block| self.signal_leader(block, barriers, Completion::Transformed))?;
            self.acquire_split_product(block, barriers, Completion::Projected(1), phase)?;

            if wide || reuse {
                let zero = self.integer(block, 32, 0)?;
                let one = self.integer(block, 32, 1)?;
                let previous =
                    append(block, arith::cmpi(iteration, zero, IntegerComparisonPredicate::NotEqual, location)?)?;
                self.when(block, previous, |block| {
                    let alternate = append(block, arith::xori(phase, one, location)?)?;
                    // The issuer acquired the read of the peer's source directly. In the opposite direction the leader
                    // must also acquire the peer's acknowledgment before reusing its outgoing slot.
                    if wide {
                        let local =
                            append(block, arith::cmpi(rank, zero, IntegerComparisonPredicate::Equal, location)?)?;
                        self.when(block, local, |block| {
                            self.wait_cluster_barrier(block, barriers.completion(SOURCE_RELEASED), alternate)
                        })?;
                    }

                    if reuse {
                        self.acquire_split_product(block, barriers, Completion::Reduced, alternate)?;
                    }

                    Ok(())
                })?;
            }
        }

        publish(block, &widths)
    }

    /// Quantizes this thread's 32 columns of both transformed tiles to `MXFP8` and writes three encoded tiles.
    ///
    /// Each warp owns a square of 32 rows and 32 columns of both tiles. The first two encoded tiles hold those rows
    /// in the shared memory of the current block. The third holds the transpose of the first tile. Its scales cover
    /// different groups of 32 elements, so the warp transposes the original `F32` values before it computes them.
    /// The transposed rows belong to the block whose rank is `group`, so these stores can cross the cluster.
    ///
    /// Each encoded tile has 64 rows of 128 `E4M3` codes per block with the 32-byte swizzle of
    /// [`Lowering::swizzled_index`]. For 32 codes in row `r` of the block that start at column `c`, the `E8M0` scale
    /// occupies the single byte at offset `16 * (r % 32) + 4 * (r / 32) + c / 32`.
    ///
    /// # Parameters
    ///
    ///   - `block`: Block that receives the instructions.
    ///   - `group`: Index of the 64-column half that contains `column`, as a 32-bit integer.
    ///   - `row`: Row of the tiles that the thread owns, from 0 to 127.
    ///   - `column`: First of the 32 columns that the thread owns.
    ///   - `[first, second]`: The thread's 32 `F32` elements of each transformed tile.
    ///   - `tiles`: Byte addresses of the codes of the first tile, the second tile and the transpose of the first.
    ///   - `scales`: Byte addresses of the scales in the same order.
    #[allow(clippy::too_many_arguments)]
    fn publish_scaled_rows(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        group: KernelValue<'c, 't>,
        row: KernelValue<'c, 't>,
        column: KernelValue<'c, 't>,
        [first, second]: [&[KernelValue<'c, 't>]; 2],
        tiles: [KernelValue<'c, 't>; 3],
        scales: [KernelValue<'c, 't>; 3],
    ) -> Result<(), Error> {
        let location = self.location;
        let byte = self.mlir_context.signless_integer_type(8);
        let word = self.mlir_context.signless_integer_type(32);
        let cluster = self.mlir_context.llvm_pointer_type(7)?;
        let four = self.index(block, 4)?;
        let warp = self.index(block, 32)?;
        let half = self.index(block, 64)?;
        let lane = append(block, arith::remui(row, warp, location)?)?;

        let store =
            |block: &mut DetachedBlock<'c, 't>, i: usize, values: &[_], row, column, target| -> Result<(), Error> {
                let values = self.register_vector(block, values, DataType::F32)?;
                let (codes, scale) = self.quantize_mxfp8_row(block, values, 32)?;
                let arguments = BitCastArguments { source: codes, result_type: self.tmem_words(8)? };
                let words = append(block, vector::bit_cast(arguments, location)?)?;
                let local = append(block, arith::remui(row, half, location)?)?;
                let index = self.swizzled_index(block, local, column, 128, 1, 32)?;
                self.store_scaled_sectors(block, tiles[i], index, words, 0, target)?;

                // The scale goes to the same block and local row as its 32 codes. Different warps own adjacent bytes of
                // the same word.
                let rows = append(block, arith::divui(local, warp, location)?)?;
                let columns = append(block, arith::divui(column, warp, location)?)?;
                let index = self.row_major_index(block, lane, four, rows)?;
                let index = self.row_major_index(block, index, four, columns)?;
                let offset = append(block, arith::index_castui(index, word, location)?)?;
                let address = append(block, arith::addi(scales[i], offset, location)?)?;
                let pointer = self.shared_pointer_at(block, address)?;
                let scale = append(block, arith::trunci(scale, byte, location)?)?;
                let pointer = if let Some(target) = target {
                    append(block, nvvm::mapa(&[pointer, target], &[cluster.as_ref()], &[], false, location)?)?
                } else {
                    pointer
                };
                block.append_operation(llvm::store(scale, pointer, Some(1), false, location)?)?;
                Ok(())
            };

        store(block, 0, first, row, column, None)?;
        store(block, 1, second, row, column, None)?;

        // Transpose the warp's square by exchanging one bit of the row and column indices at a time. In each pair of
        // threads, only the elements whose column bit differs from the thread's row bit cross to the other thread.
        let mut transposed: [_; 32] = first.try_into().unwrap();
        let zero = self.index(block, 0)?;
        for bit in [1, 2, 4, 8, 16] {
            let mask = self.index(block, bit)?;
            let high = append(block, arith::andi(lane, mask, location)?)?;
            let high = append(block, arith::cmpi(high, zero, IntegerComparisonPredicate::NotEqual, location)?)?;
            for i in (0..32).filter(|i| i & bit == 0) {
                let left = transposed[i];
                let right = transposed[i + bit];
                let value = append(block, arith::select(high, left, right, location)?)?;
                let value = self.shuffle(block, value, bit as u64)?;
                transposed[i] = append(block, arith::select(high, value, left, location)?)?;
                transposed[i + bit] = append(block, arith::select(high, right, value, location)?)?;
            }
        }

        let target_row = append(block, arith::addi(column, lane, location)?)?;
        let target_column = append(block, arith::subi(row, lane, location)?)?;
        store(block, 2, &transposed, target_row, target_column, Some(group))
    }

    /// Loads a range of columns of each needed projection from tensor memory and appends the elements to `values`.
    ///
    /// The function reads as many columns of each projection as `widths` requests, starting `first` columns after the
    /// offset returned by `column`. Each offset is relative to `lane` in the rows of the current warp. Every thread of
    /// the warp must take part in the load.
    #[allow(clippy::too_many_arguments)]
    fn load_projections(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        rows: &Rows,
        lane: KernelValue<'c, 't>,
        column: impl Fn(usize) -> usize,
        first: usize,
        widths: &[usize],
        values: &mut [Vec<KernelValue<'c, 't>>],
    ) -> Result<(), Error> {
        let element = self.mlir_context.float32_type().as_ref();
        for (position, id) in rows.products.iter().enumerate() {
            if widths[id.index()] == 0 {
                continue;
            }

            let width = widths[id.index()];
            let strip = self.tmem_load_vector(block, lane, column(position) + first, width)?;
            for column in 0..width {
                let index = self.integer(block, 32, column as u64)?;
                values[id.index()].push(append(block, llvm::extract_element(strip, index, element, self.location)?)?);
            }
        }

        Ok(())
    }

    /// Returns a shared memory pointer to one element of the square `BF16` product input at the byte address `base`.
    /// The element order uses the same swizzle as the matrix descriptor of the input.
    fn product_input_pointer(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        base: KernelValue<'c, 't>,
        row: KernelValue<'c, 't>,
        column: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let index = self.swizzled_index(block, row, column, 128, 2, 32)?;
        let index =
            append(block, arith::index_castui(index, self.mlir_context.signless_integer_type(32), self.location)?)?;
        let bytes = self.integer(block, 32, 2)?;
        let offset = append(block, arith::muli(index, bytes, self.location)?)?;
        let address = append(block, arith::addi(base, offset, self.location)?)?;
        self.shared_pointer_at(block, address)
    }

    /// Loads the elements that a thread owns of a staged tile. `address` is the shared byte address of its first column
    /// in the first row, and `start` selects the row and the distance between columns.
    ///
    /// Consecutive elements share wide loads. The columns of a transposed tile need one load each, and the threads of a
    /// warp then read neighboring elements.
    fn staged_row(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        address: KernelValue<'c, 't>,
        row: StagedRow,
        data_type: DataType,
        start: RowStart<'c, 't>,
    ) -> Result<Vec<KernelValue<'c, 't>>, Error> {
        let location = self.location;
        let RowStart { row: thread, interleaved, .. } = start;
        let bytes = data_type.bit_width() / 8;
        let element = element_type(self.mlir_context, data_type)?;
        let period = self.index(block, row.period)?;
        let position = append(block, arith::remui(thread, period, location)?)?;
        let group = append(block, arith::divui(thread, period, location)?)?;
        let row_bytes = self.index(block, row.row_stride * bytes)?;
        let group_bytes = self.index(block, row.group * bytes)?;
        let start = append(block, arith::muli(group, group_bytes, location)?)?;
        let start = self.row_major_index(block, position, row_bytes, start)?;
        let start = append(block, arith::index_castui(start, self.mlir_context.signless_integer_type(32), location)?)?;
        let base = append(block, arith::addi(address, start, location)?)?;

        let mut values = Vec::with_capacity(row.width);
        if row.width > 1 && interleaved && row.column_stride == 1 {
            let alignment = [row.row_stride, row.group, 2].into_iter().filter(|&stride| stride != 0);
            let alignment = Some((alignment.map(|stride| 1 << stride.trailing_zeros()).min().unwrap() * bytes) as i64);
            let dimensions = [VectorTypeDimension::Fixed(2)];
            let vector = self.mlir_context.vector_type(element, &dimensions, location)?;
            for pair in 0..row.width / 2 {
                let address = self.add_offset(block, base, pair * 8 * bytes)?;
                let pointer = self.shared_pointer_at(block, address)?;
                let elements = append(block, llvm::load(pointer, vector, alignment, false, location)?)?;
                self.unpack_row_pair(block, elements, element, &mut values)?;
            }
        } else if row.width > 1 && row.column_stride == 1 {
            let alignment = [row.row_stride * bytes, row.group * bytes, 16]
                .into_iter()
                .filter(|&size| size != 0)
                .map(|size| 1usize << size.trailing_zeros())
                .min()
                .unwrap();
            let pointer = self.shared_pointer_at(block, base)?;
            let dimensions = [VectorTypeDimension::Fixed(row.width)];
            let vector = self.mlir_context.vector_type(element, &dimensions, location)?;
            let elements = append(block, llvm::load(pointer, vector, Some(alignment as i64), false, location)?)?;
            for column in 0..row.width {
                let index = self.integer(block, 32, column as u64)?;
                values.push(append(block, llvm::extract_element(elements, index, element, location)?)?);
            }
        } else {
            for column in 0..row.width {
                let column = if interleaved { column / 2 * 8 + column % 2 } else { column };
                let address = self.add_offset(block, base, column * row.column_stride * bytes)?;
                let pointer = self.shared_pointer_at(block, address)?;
                values.push(append(block, llvm::load(pointer, element, Some(bytes as i64), false, location)?)?);
            }
        }

        Ok(values)
    }

    /// Emits a proof that the planned predicate is true in every column of every row that the current warp owns.
    ///
    /// The function computes a lower and an upper bound of each `U32` value over the columns of row `thread`. For
    /// example, `max(x) < min(y)` implies `x < y` in every column. The threads of the warp then vote, so the returned
    /// Boolean has the same value on all of them and is true only if every thread proved its own row. A false result
    /// does not mean that the predicate is false. The intervals can overlap, and the caller must then evaluate the
    /// original predicate at every column.
    ///
    /// Returns `None` if the plan has no predicate or if an input of the predicate has no known bounds. The caller then
    /// evaluates the predicate like any other instruction.
    fn all_columns<Extension: KernelExtension>(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        rows: &Rows,
        inputs: &[(AtomId, KernelValue<'c, 't>)],
        thread: KernelValue<'c, 't>,
    ) -> Result<Option<KernelValue<'c, 't>>, Error> {
        let Some(predicate) = rows.predicate else { return Ok(None) };
        let location = self.location;
        let word = self.mlir_context.signless_integer_type(32);

        let data_type =
            |id: AtomId| body.atoms()[id.index()].r#type().as_array_type().ok().map(|array| array.data_type());

        let zero = self.integer(block, 32, 0)?;
        let maximum = self.integer(block, 32, u64::from(u32::MAX))?;

        // `bounds` holds the inclusive lower and upper bounds of each value over this row. `sufficient` holds, for each
        // other comparison, a condition that implies the comparison in every column.
        let mut bounds = vec![None; rows.widths.len()];
        let mut sufficient = vec![None; rows.widths.len()];

        // Skip staged tiles in which each thread has its own row. A bound on the first row says nothing about the rows
        // that other threads read from the same tile.
        for &(id, input) in inputs {
            let width = rows.widths[id.index()];
            if width == 0 || rows.staged.iter().any(|(atom, _)| *atom == id) {
                continue;
            } else if width == 1 {
                bounds[id.index()] = Some((input, input));
            } else if (width == 16 || width.is_multiple_of(32)) && data_type(id) == Some(DataType::U32) {
                bounds[id.index()] = Some(self.shared_row_bounds(block, input, width, zero, maximum)?);
            }
        }

        for &(id, row) in &rows.staged {
            if row.width == 1 && data_type(id) == Some(DataType::U32) {
                let &(_, address) = inputs.iter().find(|(atom, _)| *atom == row.load).unwrap();
                let start = RowStart { paired_column: None, row: thread, column: None, interleaved: false };
                let value = self.staged_row(block, address, row, DataType::U32, start)?[0];
                bounds[id.index()] = Some((value, value));
            }
        }

        for (index, atom) in body.atoms().iter().enumerate() {
            if rows.widths[index] != 0
                && let Some(ArrayIrValue::Array(value)) = atom.as_constant()
            {
                let value = self.literal(block, value.r#type().data_type(), splat(value).unwrap())?;
                bounds[index] = Some((value, value));
            }
        }

        for instruction in body.instructions() {
            let [output] = instruction.outputs() else { continue };
            let width = rows.widths[output.index()];
            if width == 0 || rows.staged.iter().any(|(atom, _)| atom == output) {
                continue;
            }

            let KernelOperation::Portable(ArrayIrOperation::Array(operation)) = instruction.operation() else {
                continue;
            };

            let inputs = instruction.inputs();
            let input = |index: usize| bounds[inputs[index].index()];

            if let ArrayOperation::Compare(compare) = operation
                && data_type(inputs[0]) == Some(DataType::U32)
                && let (Some((low, high)), Some((other_low, other_high))) = (input(0), input(1))
            {
                // The least favorable pair of endpoints decides whether the comparison holds in every column.
                let pair = match compare.direction() {
                    ComparisonDirection::LessThan | ComparisonDirection::LessThanOrEqual => [high, other_low],
                    ComparisonDirection::GreaterThan | ComparisonDirection::GreaterThanOrEqual => [low, other_high],
                    ComparisonDirection::Equal | ComparisonDirection::NotEqual => continue,
                };

                let condition = self.scalar(block, operation, DataType::U32, DataType::Boolean, &pair)?;

                if *output == predicate {
                    let vote = self.integer_intrinsic(block, "llvm.nvvm.vote.all.sync", &[maximum, condition], 1)?;
                    return Ok(Some(vote));
                }

                sufficient[output.index()] = Some(condition);

                continue;
            }

            if matches!(
                operation,
                ArrayOperation::Reshape(_) | ArrayOperation::Broadcast(_) | ArrayOperation::BroadcastLike(_),
            ) {
                bounds[output.index()] = input(0);
                continue;
            }

            if data_type(*output) != Some(DataType::U32) {
                continue;
            }

            let result = match operation {
                ArrayOperation::Iota(_) | ArrayOperation::IotaLike(_) => {
                    let axis = match operation {
                        ArrayOperation::Iota(iota) => iota.dimension(),
                        ArrayOperation::IotaLike(iota) => iota.dimension(),
                        _ => unreachable!(),
                    };

                    let dimensions = shape(body.atoms()[output.index()].r#type().as_array_type().unwrap())?;
                    if dimensions[axis] == 1 {
                        Some((zero, zero))
                    } else if width > 1 && axis == dimensions.len() - 1 {
                        Some((zero, self.integer(block, 32, (width - 1) as u64)?))
                    } else {
                        let row = append(block, arith::index_castui(thread, word, location)?)?;
                        Some((row, row))
                    }
                }
                ArrayOperation::Select(_)
                    if width > 1
                        && let (Some(condition), Some((low, high))) = (sufficient[inputs[0].index()], input(1)) =>
                {
                    // The bounds of the true input apply only if every column selects it. Otherwise use the full range.
                    let lower = append(block, arith::select(condition, low, zero, location)?)?;
                    let upper = append(block, arith::select(condition, high, maximum, location)?)?;
                    Some((lower, upper))
                }
                ArrayOperation::Add(_)
                    if width > 1
                        && let (Some((low, high)), Some((other_low, other_high))) = (input(0), input(1)) =>
                {
                    // Unsigned addition is monotone only when the upper endpoints add without wrapping. If they wrap,
                    // use the full range.
                    let lower = append(block, arith::addi(low, other_low, location)?)?;
                    let upper = append(block, arith::addi(high, other_high, location)?)?;
                    let overflow = append(
                        block,
                        arith::cmpi(upper, high, IntegerComparisonPredicate::UnsignedLessThan, location)?,
                    )?;
                    let lower = append(block, arith::select(overflow, zero, lower, location)?)?;
                    let upper = append(block, arith::select(overflow, maximum, upper, location)?)?;
                    Some((lower, upper))
                }
                _ if width == 1 && is_pointwise(operation) => {
                    let Some(arguments) = inputs
                        .iter()
                        .map(|id| {
                            let (low, high) = bounds[id.index()]?;
                            (low == high).then_some(low)
                        })
                        .collect::<Option<Vec<_>>>()
                    else {
                        continue;
                    };
                    let source = data_type(*inputs.last().unwrap()).unwrap();
                    let value = self.scalar(block, operation, source, DataType::U32, &arguments)?;
                    Some((value, value))
                }
                _ => None,
            };

            bounds[output.index()] = result;
        }

        Ok(None)
    }

    /// Returns the minimum and maximum of a staged `U32` row that every thread shares.
    ///
    /// Every thread would otherwise read the same row in its entirety. Instead, each of the 32 threads of the warp
    /// reads every 32nd element, and two warp reductions combine the partial results. The row starts at the shared byte
    /// address `input` and `width` must be 16 or a multiple of 32. The caller supplies `zero` and the largest `U32`
    /// value `maximum`, which initialize the two results. `maximum` also serves as the mask that selects all threads
    /// of the warp.
    fn shared_row_bounds(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        input: KernelValue<'c, 't>,
        width: usize,
        zero: KernelValue<'c, 't>,
        maximum: KernelValue<'c, 't>,
    ) -> Result<(KernelValue<'c, 't>, KernelValue<'c, 't>), Error> {
        let location = self.location;
        let word = self.mlir_context.signless_integer_type(32);
        let thread = append(block, arith::index_castui(self.thread, word, location)?)?;

        // For a row of 16 elements both halves of the warp read the same elements. Duplicate values leave the minimum
        // and the maximum unchanged.
        let mask = self.integer(block, 32, (width.min(32) - 1) as u64)?;
        let column = append(block, arith::andi(thread, mask, location)?)?;
        let stride = self.integer(block, 32, 4)?;
        let offset = append(block, arith::muli(column, stride, location)?)?;
        let base = append(block, arith::addi(input, offset, location)?)?;

        let mut lower = maximum;
        let mut upper = zero;
        for start in (0..width).step_by(32) {
            let address = self.add_offset(block, base, start * 4)?;
            let pointer = self.shared_pointer_at(block, address)?;
            let value = append(block, llvm::load(pointer, word, Some(4), false, location)?)?;
            lower = append(block, arith::minui(lower, value, location)?)?;
            upper = append(block, arith::maxui(upper, value, location)?)?;
        }

        let lower = self.integer_intrinsic(block, "llvm.nvvm.redux.sync.umin", &[lower, maximum], 32)?;
        let upper = self.integer_intrinsic(block, "llvm.nvvm.redux.sync.umax", &[upper, maximum], 32)?;

        Ok((lower, upper))
    }

    /// Loads the requested elements of each source in `captures` into `values`.
    ///
    /// `widths` gives the number of elements to load for each atom and zero skips the atom. `start` selects the row and
    /// the first column. A staged tile with a row for each thread is skipped if `values` already holds its elements, so
    /// it needs only one read even when the projections become available separately.
    fn load_row_inputs<Extension: KernelExtension>(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        rows: &Rows,
        captures: &[(AtomId, KernelValue<'c, 't>)],
        widths: &[usize],
        values: &mut [Vec<KernelValue<'c, 't>>],
        start: RowStart<'c, 't>,
    ) -> Result<(), Error> {
        let array = |id: AtomId| body.atoms()[id.index()].r#type().as_array_type().unwrap().clone();

        let location = self.location;
        let address = |block: &mut DetachedBlock<'c, 't>, base, stride| -> Result<_, Error> {
            let Some(first) = start.column else { return Ok(base) };
            let bytes = self.index(block, stride)?;
            let offset = append(block, arith::muli(first, bytes, location)?)?;
            let offset =
                append(block, arith::index_castui(offset, self.mlir_context.signless_integer_type(32), location)?)?;
            append(block, arith::addi(base, offset, location)?)
        };

        for &(id, input) in captures {
            let width = widths[id.index()];
            if width == 0 || rows.staged.iter().any(|(atom, _)| *atom == id) {
                continue;
            }

            if width == 1 {
                values[id.index()].push(input);
                continue;
            }

            let data_type = array(id).data_type();
            if start.interleaved {
                // All threads read the same row, each at its own columns.
                let row = StagedRow { load: id, period: rows.height, group: 0, row_stride: 0, column_stride: 1, width };
                let base = address(block, input, data_type.bit_width() / 8)?;
                values[id.index()] = self.staged_row(block, base, row, data_type, start)?;
                continue;
            }

            let element = element_type(self.mlir_context, data_type)?;
            let (row, offset) = if let Some(index) = rows.products.iter().position(|&product| product == id) {
                (input, index * width)
            } else {
                // Every thread reads the same row. A single aligned vector lets the backend use wide shared loads.
                let address = address(block, input, data_type.bit_width() / 8)?;
                let pointer = self.shared_pointer_at(block, address)?;
                let dimensions = [VectorTypeDimension::Fixed(width)];
                let vector = self.mlir_context.vector_type(element, &dimensions, location)?;
                (append(block, llvm::load(pointer, vector, Some(16), false, location)?)?, 0)
            };

            values[id.index()].reserve(width);

            for position in offset..offset + width {
                let index = self.integer(block, 32, position as u64)?;
                values[id.index()].push(append(block, llvm::extract_element(row, index, element, location)?)?);
            }
        }

        for &(id, row) in &rows.staged {
            let width = widths[id.index()];
            if width != 0 && values[id.index()].is_empty() {
                let &(_, base) = captures.iter().find(|(atom, _)| *atom == row.load).unwrap();
                let data_type = array(id).data_type();
                let stride = row.column_stride * (data_type.bit_width() / 8);
                let base = if width == 1 { base } else { address(block, base, stride)? };
                values[id.index()] = self.staged_row(block, base, StagedRow { width, ..row }, data_type, start)?;
            }
        }

        Ok(())
    }

    /// Emits the constants and instructions with non-zero widths in source order and stores their elements in `values`.
    ///
    /// The caller must have loaded the sources with [`Lowering::load_row_inputs`] or [`Lowering::load_projections`].
    /// On return, each entry of `values` with a non-zero width holds that number of elements.
    ///
    /// With [`Selections::Guarded`], each selection on the planned predicate becomes an `scf.if`. The direct path
    /// yields the true input. The fallback block reuses the values that the enclosing block already computed and
    /// evaluates just the predicate, its missing producers and the selection.
    /// It receives no further guard. All other instructions run once in the enclosing block on both paths, so their
    /// evaluation order and rounding do not depend on which path runs.
    #[allow(clippy::too_many_arguments)]
    fn evaluate_rows<Extension: KernelExtension>(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        rows: &Rows,
        captures: &[(AtomId, KernelValue<'c, 't>)],
        widths: &[usize],
        values: &mut [Vec<KernelValue<'c, 't>>],
        start: RowStart<'c, 't>,
        selections: Selections<'c, 't>,
    ) -> Result<(), Error> {
        let array = |id: AtomId| body.atoms()[id.index()].r#type().as_array_type().unwrap().clone();

        let reassociate = self.row_reduction != RowReduction::Ordered && rows.can_reassociate();
        let (fuse, polynomial) = match self.exponential {
            Exponential::Default | Exponential::Approximate => (false, None),
            Exponential::FusedDifferences | Exponential::BaseTwoDifferences => (true, None),
            Exponential::Mixed(cubic) => (true, Some(cubic)),
        };
        let fuse = fuse && rows.can_fuse_differences();
        let location = self.location;
        for (index, atom) in body.atoms().iter().enumerate() {
            let width = widths[index];
            if width == 0 {
                continue;
            }

            if let Some(constant) = atom.as_constant() {
                let value = match constant {
                    ArrayIrValue::Array(value) => {
                        self.literal(block, value.r#type().data_type(), splat(value).unwrap())?
                    }
                    ArrayIrValue::Dimension(value) => self.index(block, value.extent())?,
                    ArrayIrValue::Reference(_) => unreachable!(),
                };

                values[index] = vec![value; width];
            }
        }

        for instruction in body.instructions() {
            let [output] = instruction.outputs() else { continue };
            let width = widths[output.index()];
            if width == 0 || rows.products.contains(output) || rows.staged.iter().any(|(atom, _)| atom == output) {
                continue;
            }

            let inputs = instruction.inputs();
            let input = |index: usize| &values[inputs[index].index()];

            values[output.index()] = match instruction.operation() {
                KernelOperation::TileLoad(_) => continue,
                KernelOperation::Portable(ArrayIrOperation::Dimension(operation)) => {
                    let arguments = inputs.iter().map(|id| values[id.index()][0]).collect::<Vec<_>>();
                    vec![self.dimension(block, operation, &arguments)?]
                }
                KernelOperation::Portable(ArrayIrOperation::DimensionToScalar(_)) => {
                    let integer = self.mlir_context.signless_integer_type(64);
                    vec![append(block, arith::index_cast(input(0)[0], integer, location)?)?]
                }
                KernelOperation::Portable(ArrayIrOperation::Array(operation)) => {
                    let data_type = array(*output).data_type();
                    match operation {
                        ArrayOperation::Zero(_) | ArrayOperation::ZeroLike(_) => {
                            vec![self.literal(block, data_type, 0)?; width]
                        }
                        ArrayOperation::One(_) | ArrayOperation::OneLike(_) => {
                            vec![self.literal(block, data_type, one_bits(data_type))?; width]
                        }
                        ArrayOperation::Constant(constant) => {
                            vec![self.literal(block, data_type, splat(constant.value()).unwrap())?; width]
                        }
                        ArrayOperation::FillLike(fill) => {
                            let bits = element_bits(&fill.value().logical_bytes());
                            vec![self.literal(block, data_type, bits)?; width]
                        }
                        ArrayOperation::Iota(_) | ArrayOperation::IotaLike(_) => {
                            let axis = match operation {
                                ArrayOperation::Iota(iota) => iota.dimension(),
                                ArrayOperation::IotaLike(iota) => iota.dimension(),
                                _ => unreachable!(),
                            };

                            let dimensions = shape(&array(*output))?;
                            if width > 1 && axis == dimensions.len() - 1 {
                                let mut row = Vec::with_capacity(width);
                                for column in 0..width {
                                    let column = if start.interleaved { column / 2 * 8 + column % 2 } else { column };
                                    let mut coordinate = self.index(block, column)?;
                                    if let Some(first) = start.column {
                                        coordinate = append(block, arith::addi(first, coordinate, location)?)?;
                                    }
                                    row.push(self.iota(block, coordinate, data_type)?);
                                }
                                row
                            } else {
                                let coordinate = if dimensions[axis] == 1 { self.index(block, 0)? } else { start.row };
                                vec![self.iota(block, coordinate, data_type)?; width]
                            }
                        }
                        ArrayOperation::Select(_) if rows.projection_mask == Some(*output) => {
                            broadcast(input(1), width)
                        }
                        ArrayOperation::Select(_)
                            if Some(inputs[0]) == rows.predicate && matches!(selections, Selections::Proven) =>
                        {
                            broadcast(input(1), width)
                        }
                        ArrayOperation::Select(_)
                            if Some(inputs[0]) == rows.predicate
                                && let Selections::Guarded(all) = selections =>
                        {
                            // Keep the predicate local to the fallback, even though another selection may evaluate it
                            // again. Retaining a wide row of Booleans across other operations would keep those
                            // registers live even on the direct path.
                            let mut direct =
                                self.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
                            let selected = broadcast(input(1), width);

                            direct.append_operation(scf::r#yield(&selected, location)?)?;

                            let mut fallback =
                                self.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
                            let mut needed = rows.required_widths(body, [inputs[0]], None);
                            for (required, value) in needed.iter_mut().zip(values.iter()) {
                                *required = if value.is_empty() { (*required).min(width) } else { 0 };
                            }
                            needed[output.index()] = width;
                            let mut local = values.to_vec();

                            self.load_row_inputs(&mut fallback, body, rows, captures, &needed, &mut local, start)?;
                            self.evaluate_rows(
                                &mut fallback,
                                body,
                                rows,
                                captures,
                                &needed,
                                &mut local,
                                start,
                                Selections::Evaluated,
                            )?;

                            fallback.append_operation(scf::r#yield(&local[output.index()], location)?)?;

                            let types = vec![selected[0].r#type()?; width];
                            let branch = block.append_operation(scf::r#if(
                                all,
                                &types,
                                direct.try_into()?,
                                Some(fallback.try_into()?),
                                location,
                            )?)?;

                            (0..width)
                                .map(|index| Ok(branch.result(index)?.as_ref()))
                                .collect::<Result<Vec<_>, Error>>()?
                        }
                        ArrayOperation::Reshape(_)
                        | ArrayOperation::Transpose(_)
                        | ArrayOperation::Broadcast(_)
                        | ArrayOperation::BroadcastLike(_) => broadcast(input(0), width),
                        ArrayOperation::Reduce(reduction) if start.interleaved => {
                            vec![self.reduce_fragment(block, reduction.kind(), data_type, input(0), reassociate)?]
                        }
                        ArrayOperation::Reduce(reduction)
                            if reassociate
                                && data_type == DataType::F32
                                && matches!(reduction.kind(), ReductionKind::Sum | ReductionKind::Max) =>
                        {
                            vec![self.reassociate_row(block, reduction.kind(), input(0))?]
                        }
                        ArrayOperation::Reduce(reduction) => {
                            vec![self.reduce_row(block, reduction.kind(), data_type, input(0))?]
                        }
                        ArrayOperation::Compare(compare) if rows.relative[output.index()] => {
                            self.compare_columns(block, input(0), input(1)[0], compare.direction())?
                        }
                        ArrayOperation::Exp(_)
                            if fuse
                                && width.is_multiple_of(2)
                                && let Some((_, [x, y])) = rows.differences.iter().find(|(id, _)| id == output) =>
                        {
                            // Preserve the subtraction for any other users. Only the exponential consumes the fused
                            // argument. Each lane rounds the subtrahend first.
                            let scale = self.literal(block, data_type, u64::from(LOG2_E.to_bits()))?;
                            let scales = self.register_vector(block, &[scale, scale], data_type)?;
                            let element = self.mlir_context.float32_type().as_ref();
                            let mut row = Vec::with_capacity(width);
                            let mixed =
                                polynomial.zip(start.paired_column).filter(|_| rows.widths[output.index()] == 128);
                            for column in (0..width).step_by(2) {
                                let columns = |id: AtomId| match values[id.index()].as_slice() {
                                    [scalar] => [*scalar; 2],
                                    row => [row[column], row[column + 1]],
                                };

                                let lhs = self.register_vector(block, &columns(*x), data_type)?;
                                let scaled = if rows.projection_mask == Some(*y)
                                    && let Some(shift) = rows.base_two_shift
                                {
                                    self.register_vector(block, &columns(shift), data_type)?
                                } else {
                                    let rhs = self.register_vector(block, &columns(*y), data_type)?;
                                    append(block, arith::mulf(rhs, scales, location)?)?
                                };

                                let negative = append(block, arith::negf(scaled, location)?)?;
                                let pair = self.row_fma(block, [lhs, scales, negative])?;
                                let polynomial =
                                    mixed.filter(|(policy, first)| policy.pairs() & (1 << ((first + column) / 2)) != 0);
                                let pair = match polynomial {
                                    Some((policy, _)) => self.cubic_exp2(block, pair, policy)?,
                                    None => pair,
                                };

                                self.unpack_row_pair(block, pair, element, &mut row)?;

                                if mixed.is_some() && polynomial.is_none() {
                                    for value in &mut row[column..] {
                                        *value =
                                            self.intrinsic(block, "llvm.nvvm.ex2.approx.ftz", &[*value], element)?;
                                    }
                                }
                            }

                            if mixed.is_none() {
                                for value in &mut row {
                                    *value = self.intrinsic(block, "llvm.nvvm.ex2.approx.ftz", &[*value], element)?;
                                }
                            }

                            row
                        }
                        ArrayOperation::Exp(exp)
                            if reassociate
                                && self.exponential != Exponential::Default
                                && exp.accuracy() == Accuracy::Default
                                && data_type == DataType::F32
                                && width.is_multiple_of(2)
                                && input(0).len() == width =>
                        {
                            // Only pair the scale multiplications. Each exponential still rounds its own scaled input.
                            let scale = self.literal(block, data_type, u64::from(LOG2_E.to_bits()))?;
                            let scales = self.register_vector(block, &[scale, scale], data_type)?;
                            let element = self.mlir_context.float32_type().as_ref();

                            let mut row = Vec::with_capacity(width);
                            for columns in input(0).as_chunks::<2>().0 {
                                let source = self.register_vector(block, columns, data_type)?;
                                let pair = append(block, arith::mulf(source, scales, location)?)?;
                                self.unpack_row_pair(block, pair, element, &mut row)?;
                            }

                            for value in &mut row {
                                *value = self.intrinsic(block, "llvm.nvvm.ex2.approx.ftz", &[*value], element)?;
                            }

                            row
                        }
                        ArrayOperation::Sub(_) | ArrayOperation::Add(_) | ArrayOperation::Mul(_)
                            if data_type == DataType::F32
                                && width.is_multiple_of(2)
                                && (fuse || matches!(operation, ArrayOperation::Sub(_))) =>
                        {
                            let element = self.mlir_context.float32_type().as_ref();
                            let mut row = Vec::with_capacity(width);

                            let columns = |operand: usize, column: usize| match input(operand).as_slice() {
                                [scalar] => [*scalar; 2],
                                values => [values[column], values[column + 1]],
                            };

                            for column in (0..width).step_by(2) {
                                let left = self.register_vector(block, &columns(0, column), data_type)?;
                                let right = self.register_vector(block, &columns(1, column), data_type)?;
                                let pair = match operation {
                                    ArrayOperation::Add(_) => append(block, arith::addf(left, right, location)?)?,
                                    ArrayOperation::Mul(_) => append(block, arith::mulf(left, right, location)?)?,
                                    _ => append(block, arith::subf(left, right, location)?)?,
                                };
                                self.unpack_row_pair(block, pair, element, &mut row)?;
                            }

                            row
                        }
                        ArrayOperation::ConvertElementType(conversion)
                            if !conversion.bitcast()
                                && data_type == DataType::BF16
                                && array(inputs[0]).data_type() == DataType::F32
                                && width.is_multiple_of(2)
                                && input(0).len() == width =>
                        {
                            let element = element_type(self.mlir_context, data_type)?;
                            let dimensions = [VectorTypeDimension::Fixed(2)];
                            let target = self.mlir_context.vector_type(element, &dimensions, location)?;
                            let mut row = Vec::with_capacity(width);
                            for columns in input(0).as_chunks::<2>().0 {
                                let source = self.register_vector(block, columns, DataType::F32)?;
                                let pair = append(block, arith::truncf(source, target, location)?)?;
                                self.unpack_row_pair(block, pair, element, &mut row)?;
                            }

                            row
                        }
                        ArrayOperation::ConvertElementType(conversion)
                            if !conversion.bitcast()
                                && data_type == DataType::F8E4M3FN
                                && array(inputs[0]).data_type() == DataType::F32
                                && width.is_multiple_of(2) =>
                        {
                            // Convert adjacent columns together. Keep each byte available to later row operations.
                            let byte = self.mlir_context.signless_integer_type(8);
                            let shift = self.integer(block, 16, 8)?;
                            let mut row = Vec::with_capacity(width);
                            for &[low, high] in input(0).as_chunks::<2>().0 {
                                let pair = self.e4m3_pair(block, low, high)?;
                                row.push(append(block, arith::trunci(pair, byte, location)?)?);
                                let upper = append(block, arith::shrui(pair, shift, location)?)?;
                                row.push(append(block, arith::trunci(upper, byte, location)?)?);
                            }
                            row
                        }
                        _ => {
                            let source = array(*inputs.last().unwrap()).data_type();
                            let mut row = Vec::with_capacity(width);
                            let mut elements = Vec::with_capacity(inputs.len());
                            for column in 0..width {
                                elements.clear();
                                for id in inputs {
                                    let values = &values[id.index()];
                                    elements.push(values[if values.len() == 1 { 0 } else { column }]);
                                }

                                row.push(self.scalar(block, operation, source, data_type, &elements)?);
                            }

                            row
                        }
                    }
                }
                _ => unreachable!(),
            };
        }

        Ok(())
    }

    /// Compute the floor with one packed, downward-rounded addition. At 3 × 2²² the spacing of adjacent `F32` numbers
    /// is one, and the low bits of the biased result encode the integer exponent. Shift these bits into the exponent
    /// field of the cubic evaluated on the remainder.
    fn cubic_exp2(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        argument: KernelValue<'c, 't>,
        policy: CubicExp2,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let [c0, c1, c2, c3] = policy.coefficients().map(|bits| u64::from(bits) * 0x1_0000_0001);
        let assembly = format!(
            r#"{{
            .reg .b32 x, y, a, b;
            .reg .b64 z, bias, whole, frac, p, c;
            mov.b64 {{x, y}}, $1;
            max.f32 x, x, 0fC2FE0000;
            max.f32 y, y, 0fC2FE0000;
            mov.b64 z, {{x, y}};
            mov.b64 bias, 0x4b4000004b400000;
            add.rm.f32x2 whole, z, bias;
            sub.rn.f32x2 frac, whole, bias;
            sub.rn.f32x2 frac, z, frac;
            mov.b64 p, 0x{c3:016x};
            mov.b64 c, 0x{c2:016x};
            fma.rn.f32x2 p, p, frac, c;
            mov.b64 c, 0x{c1:016x};
            fma.rn.f32x2 p, p, frac, c;
            mov.b64 c, 0x{c0:016x};
            fma.rn.f32x2 p, p, frac, c;
            mov.b64 {{x, y}}, whole;
            mov.b64 {{a, b}}, p;
            shl.b32 x, x, 23;
            shl.b32 y, y, 23;
            add.u32 a, a, x;
            add.u32 b, b, y;
            mov.b64 $0, {{a, b}};
        }}"#
        );
        let word = self.mlir_context.signless_integer_type(64).as_ref();
        let packed = append(block, llvm::bitcast(argument, word, self.location)?)?;
        let result = append(
            block,
            llvm::inline_asm(
                &[packed],
                word,
                self.mlir_context.string_attribute(assembly.as_str()).as_ref(),
                self.mlir_context.string_attribute("=l,l").as_ref(),
                false,
                false,
                None,
                None,
                None,
                self.location,
            )?,
        )?;
        append(block, llvm::bitcast(result, argument.r#type()?, self.location)?)
    }

    /// Keeps the two `F32` lanes of a row difference together. LLVM otherwise scalarizes the vector FMA before
    /// instruction selection. A bitcast preserves the lane order in each 64-bit register.
    fn row_fma(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        inputs: [KernelValue<'c, 't>; 3],
    ) -> Result<KernelValue<'c, 't>, Error> {
        let pair = inputs[0].r#type()?;
        let word = self.mlir_context.signless_integer_type(64).as_ref();
        let mut packed = inputs;
        for value in &mut packed {
            *value = append(block, llvm::bitcast(*value, word, self.location)?)?;
        }
        let product = append(
            block,
            llvm::inline_asm(
                &packed,
                word,
                self.mlir_context.string_attribute("fma.rn.f32x2 $0, $1, $2, $3;").as_ref(),
                self.mlir_context.string_attribute("=l,l,l,l").as_ref(),
                false,
                false,
                None,
                None,
                None,
                self.location,
            )?,
        )?;
        append(block, llvm::bitcast(product, pair, self.location)?)
    }

    /// Makes both columns of a packed result available to subsequent scalar operations and ordered reductions.
    fn unpack_row_pair(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        pair: KernelValue<'c, 't>,
        element: TypeRef<'c, 't>,
        row: &mut Vec<KernelValue<'c, 't>>,
    ) -> Result<(), Error> {
        for position in 0..2 {
            let index = self.integer(block, 32, position)?;
            row.push(append(block, llvm::extract_element(pair, index, element, self.location)?)?);
        }

        Ok(())
    }

    /// Compares consecutive unsigned columns with a common bound and returns one Boolean per column.
    ///
    /// Subtracting the first column from both sides lets the compiler fold the offset of each column to a constant. The
    /// order reverses exactly when one of the two subtractions wraps, so the function inverts the result in that case.
    /// The comparison is therefore exact even if the column indices wrap around within the row.
    fn compare_columns(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        columns: &[KernelValue<'c, 't>],
        bound: KernelValue<'c, 't>,
        direction: ComparisonDirection,
    ) -> Result<Vec<KernelValue<'c, 't>>, Error> {
        let location = self.location;
        let predicate = integer_predicate(direction, false);
        let less = IntegerComparisonPredicate::UnsignedLessThan;
        let first = columns[0];
        let limit = append(block, arith::subi(bound, first, location)?)?;
        let below = append(block, arith::cmpi(bound, first, less, location)?)?;

        let mut row = Vec::with_capacity(columns.len());
        for &column in columns {
            let offset = append(block, arith::subi(column, first, location)?)?;
            let within = append(block, arith::cmpi(offset, limit, predicate, location)?)?;
            let wrapped = append(block, arith::cmpi(column, first, less, location)?)?;
            let reverse = append(block, arith::xori(below, wrapped, location)?)?;
            row.push(append(block, arith::xori(within, reverse, location)?)?);
        }

        Ok(row)
    }

    /// Each accumulator visits columns with the same index modulo four or eight in ascending order. The
    /// caller selects only sums and maxima of rows comprising whole groups of eight. The final operation includes the
    /// identity so that a sum of negative zeros still returns positive zero.
    fn reassociate_row(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        kind: ReductionKind,
        row: &[KernelValue<'c, 't>],
    ) -> Result<KernelValue<'c, 't>, Error> {
        let identity = self.literal(block, DataType::F32, reduction_identity(kind, DataType::F32))?;
        if self.row_reduction == RowReduction::Four {
            let (first, remaining) = row.split_first_chunk::<4>().unwrap();
            let mut partials = *first;
            for group in remaining.as_chunks::<4>().0 {
                for (sum, &column) in partials.iter_mut().zip(group) {
                    *sum = self.combine(block, kind, DataType::F32, None, *sum, column)?;
                }
            }
            let left = self.combine(block, kind, DataType::F32, None, partials[0], partials[1])?;
            let right = self.combine(block, kind, DataType::F32, None, partials[2], partials[3])?;
            let partial = self.combine(block, kind, DataType::F32, None, left, right)?;
            return self.combine(block, kind, DataType::F32, None, identity, partial);
        }

        let (first, remaining) = row.split_first_chunk::<8>().unwrap();
        let partial = if kind == ReductionKind::Sum {
            // Combine adjacent pairs before adding the two lanes. This preserves the pairing used to round the same
            // elements for a matrix product while keeping the unrounded values for the sum.
            let mut sums = [
                self.register_vector(block, &first[0..2], DataType::F32)?,
                self.register_vector(block, &first[2..4], DataType::F32)?,
                self.register_vector(block, &first[4..6], DataType::F32)?,
                self.register_vector(block, &first[6..8], DataType::F32)?,
            ];
            for group in remaining.as_chunks::<8>().0 {
                for (sum, pair) in sums.iter_mut().zip(group.as_chunks::<2>().0) {
                    let pair = self.register_vector(block, pair, DataType::F32)?;
                    *sum = append(block, arith::addf(*sum, pair, self.location)?)?;
                }
            }

            let left = append(block, arith::addf(sums[0], sums[1], self.location)?)?;
            let right = append(block, arith::addf(sums[2], sums[3], self.location)?)?;
            let pair = append(block, arith::addf(left, right, self.location)?)?;
            let mut lanes = Vec::with_capacity(2);
            self.unpack_row_pair(block, pair, self.mlir_context.float32_type().as_ref(), &mut lanes)?;
            append(block, arith::addf(lanes[0], lanes[1], self.location)?)?
        } else {
            let mut maxima = *first;
            for group in remaining.as_chunks::<8>().0 {
                for (maximum, &value) in maxima.iter_mut().zip(group) {
                    *maximum = self.combine(block, kind, DataType::F32, None, *maximum, value)?;
                }
            }

            for count in [4, 2, 1] {
                for i in 0..count {
                    maxima[i] = self.combine(block, kind, DataType::F32, None, maxima[2 * i], maxima[2 * i + 1])?;
                }
            }

            maxima[0]
        };

        self.combine(block, kind, DataType::F32, None, identity, partial)
    }

    /// Reduces a row whose columns are [interleaved](RowStart::interleaved) between four consecutive threads, which all
    /// receive the result.
    ///
    /// Thread `k` of the four owns the columns `2 * k` and `2 * k + 1` of every group of eight.
    ///
    /// ```text
    /// independent   two partial results per thread ─▶ exchange at distance 1 ─▶ distance 2 ─▶ add the two results
    /// ordered       thread 0 folds columns 0..2 ─▶ thread 1 folds 2..4 ─▶ … ─▶ thread 0 folds 8..10 ─▶ …
    /// ```
    ///
    /// The first form adds the same partial sums as [`Self::reassociate_row`] with eight accumulators, so the rounding
    /// is identical. It also serves the reductions whose result never depends on the order, i.e., extrema and integer
    /// sums. The second form preserves the order of [`Self::reduce_row`] at the cost of one exchange per pair of
    /// columns.
    fn reduce_fragment(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        kind: ReductionKind,
        data_type: DataType,
        fragment: &[KernelValue<'c, 't>],
        reassociate: bool,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let location = self.location;
        let pairs = fragment.as_chunks::<2>().0;
        let identity = self.literal(block, data_type, reduction_identity(kind, data_type))?;
        let extremum =
            matches!(kind, ReductionKind::Max | ReductionKind::Min | ReductionKind::Any | ReductionKind::All);
        let (shift, result) = if extremum
            || data_type != DataType::F32
            || reassociate && kind == ReductionKind::Sum && self.row_reduction == RowReduction::Eight
        {
            let [mut low, mut high] = pairs[0];
            for &[first, second] in &pairs[1..] {
                low = self.combine(block, kind, data_type, None, low, first)?;
                high = self.combine(block, kind, data_type, None, high, second)?;
            }

            // An extremum needs only one exchanged value. A sum has to keep the two partial sums apart until the end.
            if extremum {
                low = self.combine(block, kind, data_type, None, low, high)?;
                for bit in [1, 2] {
                    let peer = self.shuffle(block, low, bit)?;
                    low = self.combine(block, kind, data_type, None, low, peer)?;
                }
            } else {
                for bit in [1, 2] {
                    for partial in [&mut low, &mut high] {
                        let peer = self.shuffle(block, *partial, bit)?;
                        *partial = self.combine(block, kind, data_type, None, *partial, peer)?;
                    }
                }
                low = self.combine(block, kind, data_type, None, low, high)?;
            }

            (None, self.combine(block, kind, data_type, None, identity, low)?)
        } else {
            let shift = if kind == ReductionKind::LogSumExp {
                let maximum = self.reduce_fragment(block, ReductionKind::Max, data_type, fragment, false)?;
                Some(self.reduction_shift(block, data_type, maximum)?)
            } else {
                None
            };

            let word = self.mlir_context.signless_integer_type(32);
            let thread = append(block, arith::index_castui(self.thread, word, location)?)?;
            let mask = self.integer(block, 32, 28)?;
            let first = append(block, arith::andi(thread, mask, location)?)?;
            let warp = self.integer(block, 32, 32)?;
            let owners = (0..4).map(|owner| self.add_offset(block, first, owner)).collect::<Result<Vec<_>, _>>()?;

            let mut result = identity;
            for pair in pairs {
                for &owner in &owners {
                    for &value in pair {
                        result = self.combine(block, kind, data_type, shift, result, value)?;
                    }
                    result = append(block, gpu::shuffle(result, owner, warp, gpu::ShuffleMode::Index, location)?)?;
                }
            }

            (shift, result)
        };

        self.reduction_result(block, kind, data_type, 4 * fragment.len(), shift, result)
    }

    /// Reduces the elements of one row to a scalar.
    ///
    /// The function uses exactly the scalar carry order of the ordinary lowering, including its initial identity. It
    /// folds the columns from first to last, because a tree reduction would round different partial sums. A logarithmic
    /// sum of exponentials first reduces the row to its maximum, which it subtracts from every element.
    fn reduce_row(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        kind: ReductionKind,
        data_type: DataType,
        row: &[KernelValue<'c, 't>],
    ) -> Result<KernelValue<'c, 't>, Error> {
        let shift = if kind == ReductionKind::LogSumExp {
            let maximum = self.reduce_row(block, ReductionKind::Max, data_type, row)?;
            Some(self.reduction_shift(block, data_type, maximum)?)
        } else {
            None
        };

        let mut result = self.literal(block, data_type, reduction_identity(kind, data_type))?;
        for &element in row {
            result = self.combine(block, kind, data_type, shift, result, element)?;
        }

        self.reduction_result(block, kind, data_type, row.len(), shift, result)
    }
}

/// Columns of one row that a thread computes next to three other threads, which own the remaining columns. Each list
/// holds the elements in the order of [`RowStart::interleaved`]. All four threads hold the same scalars.
pub(super) struct RowFragment<'c, 't> {
    /// Owned columns of the left-hand side input to the accumulating product. Empty if the loop has no update.
    pub(super) left: Vec<KernelValue<'c, 't>>,

    /// Scalar that multiplies the row of the running sum before the update, if the loop rescales the sum.
    pub(super) factor: Option<KernelValue<'c, 't>>,

    /// Row scalars for the next iteration in carry order.
    pub(super) updates: Vec<KernelValue<'c, 't>>,

    /// Owned columns of each stored array in store order. An array with one element per row has a single value.
    pub(super) stores: Vec<Vec<KernelValue<'c, 't>>>,
}

/// Register values of one thread at the end of the row operations of an iteration.
///
/// [`Lowering::compute_rows`] returns an instance and the product pipeline writes its contents to tensor memory, shared
/// memory or the destinations of the tile stores.
pub(super) struct RowValues<'c, 't> {
    /// Vector with the thread's row of the left-hand side input to the accumulating product, before block quantization
    /// if needed. Absent if the loop has no update.
    left: Option<KernelValue<'c, 't>>,

    /// Scalar that multiplies the thread's row of the running sum before the update, if the loop rescales the sum.
    factor: Option<KernelValue<'c, 't>>,

    /// Row scalars for the next iteration in carry order.
    updates: Vec<KernelValue<'c, 't>>,

    /// Elements that the thread writes for each store, in store order. A single element is a scalar and a longer row is
    /// a vector.
    stores: Vec<KernelValue<'c, 't>>,
}

impl<'c, 't> RowValues<'c, 't> {
    /// Returns this thread's row of the update input, or `None` if the loop only carries or stores row values.
    pub(super) fn left(&self) -> Option<KernelValue<'c, 't>> {
        self.left
    }

    /// Returns the factor that rescales this thread's row of the sum, if any.
    pub(super) fn factor(&self) -> Option<KernelValue<'c, 't>> {
        self.factor
    }

    /// Returns the scalar or vector for each tile store in instruction order.
    pub(super) fn stores(&self) -> &[KernelValue<'c, 't>] {
        &self.stores
    }

    /// Consumes the row results and returns the next iteration's scalars in carry order.
    pub(super) fn into_updates(self) -> Vec<KernelValue<'c, 't>> {
        self.updates
    }
}

/// Coordinates in the original arrays of the first element that a thread evaluates.
#[derive(Copy, Clone)]
struct RowStart<'c, 't> {
    /// Absolute column of a fragment of a row with prefix publication.
    paired_column: Option<usize>,

    /// Row that the thread owns.
    row: KernelValue<'c, 't>,

    /// First column. Absent if the thread evaluates a whole row, which starts at column zero.
    column: Option<KernelValue<'c, 't>>,

    /// Whether the thread owns two adjacent columns out of every eight, as in the registers of a WGMMA product. Element
    /// `i` is then `i / 2 * 8 + i % 2` columns after the first one. Otherwise the columns are consecutive.
    interleaved: bool,
}

/// Position of one thread's row in a staged tile. All distances are in elements.
///
/// The row of thread `t` starts at `(t / period) * group + (t % period) * row_stride`. Its columns are `column_stride`
/// elements apart. The second level covers tiles that concatenate several smaller matrices.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct StagedRow {
    /// Tile load that supplies the elements.
    load: AtomId,

    /// Number of consecutive threads with evenly spaced rows. This is the number of rows if a single matrix covers
    /// them.
    period: usize,

    /// Distance between the rows of threads that are `period` apart. Zero if `period` is the number of rows.
    group: usize,

    /// Distance between the rows of neighboring threads within a period. Zero if they share a row.
    row_stride: usize,

    /// Distance between the columns of a row.
    column_stride: usize,

    /// Number of columns.
    width: usize,
}

impl StagedRow {
    /// Recognizes the source positions of a matrix with `rows` rows, which have one thread each. Threads that share a
    /// row use the same position.
    ///
    /// `sources` holds the position in the tile of each matrix element in row-major order. Returns `None` if the
    /// positions do not follow the regular pattern of this type. Also returns `None` if every thread reads the same
    /// row, which a single access pattern for the whole warp already serves.
    fn new(load: AtomId, rows: usize, width: usize, sources: &[usize]) -> Option<Self> {
        let first = |row: usize| sources[row * width];
        let row_stride = first(1).checked_sub(first(0))?;
        let column_stride = if width > 1 { sources[1].checked_sub(sources[0])? } else { 1 };
        let period = (1..rows).find(|&row| first(row) != first(0) + row * row_stride).unwrap_or(rows);
        let group = if period < rows { first(period).checked_sub(first(0))? } else { 0 };
        let row = Self { load, period, group, row_stride, column_stride, width };

        let matches = sources.iter().enumerate().all(|(index, &source)| {
            let (thread, column) = (index / width, index % width);
            source == thread / period * group + thread % period * row_stride + column * column_stride
        });
        (matches && column_stride != 0 && (row_stride, group) != (0, 0)).then_some(row)
    }
}

/// Finds the arrays with `height` rows among the tile loads in `staged` and their shape changes. Each result pairs the
/// array with the position of its rows in the tile.
fn staged_rows<Extension: KernelExtension>(
    body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    staged: &[AtomId],
    height: usize,
    columns: usize,
) -> Vec<(AtomId, StagedRow)> {
    let mut rows = Vec::new();
    for (index, elements) in tile_elements(body, staged, columns).iter().enumerate() {
        let Some((load, elements)) = elements else { continue };
        let array = body.atoms()[index].r#type();
        let width = match array.as_array_type().unwrap().static_dimensions().as_deref() {
            Some([rows]) if *rows == height => 1,
            Some(&[rows, width]) if rows == height && width != 0 => width,
            _ => continue,
        };
        rows.extend(StagedRow::new(*load, height, width, elements).map(|row| (AtomId::new(index), row)));
    }
    rows
}

/// Follows the elements of each tile load in `staged` through reshapes, transpositions and broadcasts.
///
/// The result has one entry per body atom. For each array that only rearranges or repeats the elements of a tile, the
/// entry holds the output of the tile load and the position in the tile of each array element, in row-major order. All
/// other atoms have no entry, including arrays with more than `128 * columns` elements. The
/// [epilogue](crate::kernels::gpu::lowering::epilogue) also uses this function to initialize a sum from a tile.
pub(super) fn tile_elements<Extension: KernelExtension>(
    body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    staged: &[AtomId],
    columns: usize,
) -> Vec<Option<(AtomId, Vec<usize>)>> {
    let dimensions =
        |id: AtomId| body.atoms()[id.index()].r#type().as_array_type().ok().and_then(|array| array.static_dimensions());

    let mut sources: Vec<Option<(AtomId, Vec<usize>)>> = vec![None; body.atoms().len()];
    for instruction in body.instructions() {
        let [output] = instruction.outputs() else { continue };
        let Some(shape) = dimensions(*output) else { continue };

        // Shape changes here cannot reduce the element count. Avoid expanding an unrelated broadcast whose result could
        // never fit the matrix.
        let count = shape.iter().try_fold(1usize, |size, &extent| size.checked_mul(extent));
        let Some(count) = count.filter(|&size| size <= 128 * columns) else { continue };
        let elements = match instruction.operation() {
            KernelOperation::TileLoad(_) if staged.contains(output) => Some((*output, (0..count).collect::<Vec<_>>())),
            KernelOperation::Portable(ArrayIrOperation::Array(operation)) => {
                let Some((load, input)) = instruction.inputs().first().and_then(|id| sources[id.index()].as_ref())
                else {
                    continue;
                };

                match operation {
                    ArrayOperation::Reshape(_) => Some((*load, input.clone())),
                    ArrayOperation::Transpose(transpose) => {
                        transpose.permutation().normalize(shape.len()).ok().map(|permutation| {
                            let source = dimensions(instruction.inputs()[0]).unwrap();

                            let mut strides = vec![1; source.len()];
                            for axis in (1..source.len()).rev() {
                                strides[axis - 1] = strides[axis] * source[axis];
                            }

                            let elements = (0..input.len())
                                .map(|index| {
                                    let mut remaining = index;
                                    let mut position = 0;
                                    for (axis, &extent) in shape.iter().enumerate().rev() {
                                        position += remaining % extent * strides[permutation[axis]];
                                        remaining /= extent;
                                    }
                                    input[position]
                                })
                                .collect();

                            (*load, elements)
                        })
                    }
                    ArrayOperation::Broadcast(broadcast) => {
                        let source = dimensions(instruction.inputs()[0]).unwrap();
                        let axes = broadcast.output_axes();
                        let mut coordinates = vec![0; shape.len()];
                        let elements = (0..count)
                            .map(|index: usize| {
                                let mut remaining = index;
                                for (axis, &extent) in shape.iter().enumerate().rev() {
                                    coordinates[axis] = remaining % extent;
                                    remaining /= extent;
                                }
                                let position = source.iter().zip(axes).fold(0, |position, (&extent, &axis)| {
                                    position * extent + if extent == 1 { 0 } else { coordinates[axis] }
                                });
                                input[position]
                            })
                            .collect();

                        Some((*load, elements))
                    }
                    _ => None,
                }
            }
            _ => None,
        };

        sources[output.index()] = elements;
    }

    sources
}

/// Expands a row scalar to `width` columns or returns an existing row unchanged. A shape change or selection can
/// therefore repeat a scalar without changing the column indices of a row.
fn broadcast<'c, 't>(input: &[KernelValue<'c, 't>], width: usize) -> Vec<KernelValue<'c, 't>> {
    if input.len() == 1 { vec![input[0]; width] } else { input.to_vec() }
}

/// Records that a reader needs `width` elements of `input` per thread. Returns `None` if an earlier reader needs a
/// different number, because every reader must agree on whether an index selects a row or a column, even for square
/// matrices.
fn require_width(widths: &mut [usize], input: AtomId, width: usize) -> Option<()> {
    let current = &mut widths[input.index()];
    if *current != 0 && *current != width {
        return None;
    }
    *current = width;
    Some(())
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{ArrayType, bf16};
    use ryft_kernels::KernelDefinition;
    use ryft_macros::kernel;
    use ryft_mlir::dialects::func::FuncAttributes;
    use ryft_mlir::dialects::{builtin, func};
    use ryft_mlir::{Block, Context, Operation, Value};

    use crate::kernels::gpu::lowering::tests::{integer_constant, loop_id, lowering, producer};
    use crate::kernels::gpu::tests::named_operations;

    use super::*;

    /// A square product lets the same shapes express both local row operations and operations that exchange rows.
    #[kernel(crate = "ryft_kernels")]
    fn subtract_sum<const TRANSPOSE: usize>(
        #[input(data_type = BF16, rank = 2)] left: &Array,
        #[input(data_type = BF16, rank = 2)] right: &Array,
        #[output(data_type = BF16, shape = [128, 128])] output: &mut Array,
    ) {
        let product = left.load().dot::<f32>(right.load());
        #[specialize]
        let matrix = if TRANSPOSE == 1 { product.transpose([1, 0]) } else { product };
        let total = matrix.sum_keep_dims([1]);
        output.store((matrix - total) as bf16);
    }

    /// Keep the subtracted sum as a second output to check reuse of the reduction.
    fn plan(definition: &KernelDefinition) -> Option<Rows> {
        let body = definition.body().entry_region_ref();
        let [_, _, product, .., difference, conversion, _] = body.instructions() else { unreachable!() };
        let factor = difference.inputs()[1];
        Rows::new(body, 128, product.outputs().to_vec(), Some(conversion.outputs()[0]), Some(factor), &[], &[], &[])
    }

    #[test]
    fn test_rows_new() {
        let left = ArrayType::new_static(DataType::BF16, [128, 32]);
        let right = ArrayType::new_static(DataType::BF16, [32, 128]);
        let rows = plan(&subtract_sum::definition::<0>(&left, &right).unwrap()).unwrap();
        assert_eq!(rows.widths[rows.products[0].index()], 128);
        assert_eq!(rows.widths[rows.factor.unwrap().index()], 1);
        assert!(plan(&subtract_sum::definition::<1>(&left, &right).unwrap()).is_none());
    }

    #[test]
    fn test_rows_new_invariant() {
        /// One invariant element per lane suffices only when the broadcast varies along the row axis.
        #[kernel(crate = "ryft_kernels")]
        fn scale<const AXIS: usize>(
            #[input(data_type = BF16, rank = 2)] input: &Array,
            #[input(data_type = F32, rank = 1)] scales: &Array,
            #[output(data_type = BF16, shape = [128, 128])] output: &mut Array,
        ) {
            let matrix = input.load();
            let factors = scales.load();
            let mut total = zeros::<bf16>([128, 128]);
            for _index in 0..2 {
                let product = matrix.dot::<f32>(matrix);
                total += (product * factors.broadcast([128, 128], [AXIS])) as bf16;
            }
            output.store(total);
        }

        let rows = |definition: &KernelDefinition, supplied: bool| {
            let program = definition.body();
            let instruction = program.instruction(loop_id(definition)).unwrap();
            let body = program.region_ref(instruction.regions()[1]).unwrap();
            let [product, broadcast, _, conversion, ..] = body.instructions() else { unreachable!() };
            let available = if supplied { broadcast.inputs() } else { &[] };
            let left = Some(conversion.outputs()[0]);
            Rows::new(body, 128, product.outputs().to_vec(), left, None, &[], available, &[])
        };
        let matrix = ArrayType::new_static(DataType::BF16, [128, 128]);
        let scales = ArrayType::new_static(DataType::F32, [128]);
        let per_row = scale::definition::<0>(&matrix, &scales).unwrap();
        assert!(rows(&per_row, true).is_some());
        assert!(rows(&per_row, false).is_none());
        assert!(rows(&scale::definition::<1>(&matrix, &scales).unwrap(), true).is_none());
    }

    #[test]
    fn test_rows_supports_strips() {
        /// A reduction in the region prevents independent strips only when one of the requested rows needs its result.
        #[kernel(crate = "ryft_kernels")]
        fn pair(
            #[input(data_type = BF16, rank = 2)] input: &Array,
            #[output(data_type = BF16, shape = [128, 128])] left: &mut Array,
            #[output(data_type = BF16, shape = [128, 128])] right: &mut Array,
            #[output(data_type = BF16, shape = [128, 128])] centered: &mut Array,
        ) {
            let matrix = input.load();
            let first = matrix.dot::<f32>(matrix);
            let second = matrix.dot::<f32>(matrix.transpose([1, 0]));
            left.store(first as bf16);
            right.store(second as bf16);
            centered.store((second - second.sum_keep_dims([1])) as bf16);
        }

        let matrix = ArrayType::new_static(DataType::BF16, [128, 128]);
        let definition = pair::definition(&matrix).unwrap();
        let body = definition.body().entry_region_ref();
        let [_, first, _, second, _, left, _, right, .., centered] = body.instructions() else { unreachable!() };
        let products = vec![first.outputs()[0], second.outputs()[0]];
        let stores = [left.inputs()[1], right.inputs()[1]];
        let rows = Rows::new(body, 128, products.clone(), None, None, &[], &[], &stores).unwrap();
        assert!(rows.supports_strips(body, DataType::BF16));
        assert!(!rows.supports_strips(body, DataType::F32));

        let rows = Rows::new(body, 128, products.clone(), None, None, &[], &[], &products).unwrap();
        assert!(rows.supports_strips(body, DataType::F32));

        let stores = [left.inputs()[1], centered.inputs()[1]];
        let rows = Rows::new(body, 128, products, None, None, &[], &[], &stores).unwrap();
        assert!(!rows.supports_strips(body, DataType::BF16));
    }

    #[test]
    fn test_rows_supports_early_store() {
        /// The shared factor can be converted for one store while the other still needs it in full precision.
        #[kernel(crate = "ryft_kernels")]
        fn pair(
            #[input(data_type = BF16, rank = 2)] input: &Array,
            #[output(data_type = F8E4M3FN, shape = [128, 128])] left: &mut Array,
            #[output(data_type = F8E4M3FN, shape = [128, 128])] right: &mut Array,
        ) {
            let matrix = input.load();
            let first = matrix.dot::<f32>(matrix);
            let second = matrix.dot::<f32>(matrix.transpose([1, 0]));
            let factor = first * first;
            let product = (factor * second).maximum(-448.0).minimum(448.0);
            let clipped = factor.maximum(-448.0).minimum(448.0);
            left.store(product as f8e4m3fn);
            right.store(clipped as f8e4m3fn);
        }

        let matrix = ArrayType::new_static(DataType::BF16, [128, 128]);
        let definition = pair::definition(&matrix).unwrap();
        let body = definition.body().entry_region_ref();
        let [_, first, _, second, .., left, _, right] = body.instructions() else { unreachable!() };
        let products = vec![first.outputs()[0], second.outputs()[0]];
        let stores = [left.inputs()[1], right.inputs()[1]];
        let rows = Rows::new(body, 128, products.clone(), None, None, &[], &[], &stores).unwrap();
        assert!(rows.supports_strips(body, DataType::F8E4M3FN));
        assert!(rows.supports_early_store(body));

        let stores = [right.inputs()[1], left.inputs()[1]];
        let rows = Rows::new(body, 128, products, None, None, &[], &[], &stores).unwrap();
        assert!(!rows.supports_early_store(body));
    }

    #[test]
    fn test_lowering_fragment_rows() {
        /// Scales each row by its largest element and sums it. A mask hides all columns from a bound on.
        #[kernel(crate = "ryft_kernels")]
        fn scale_rows<const MASK: usize>(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[output(data_type = BF16, shape = [128, 128])] output: &mut Array,
            #[output(data_type = F32, shape = [128, 1])] sums: &mut Array,
        ) {
            let product = left.load().dot::<f32>(right.load());
            #[specialize]
            let masked = if MASK == 1 {
                let columns = iota::<u32>(128).broadcast([128, 128], [1]);
                select(columns < 200u32, product, 0.0)
            } else {
                product
            };
            let scaled = masked - masked.max_keep_dims([1]);
            sums.store(scaled.sum_keep_dims([1]));
            output.store(scaled as bf16);
        }

        let left = ArrayType::new_static(DataType::BF16, [128, 32]);
        let right = ArrayType::new_static(DataType::BF16, [32, 128]);

        for (mask, proven, expected, selections) in [
            // Without a mask the sums follow every publication. The four partial sums take 60 additions of pairs, which
            // four more additions and the identity complete.
            (false, false, [0, 0], 0),
            (true, true, [0, 0], 0),
            // The path with a mask adds the elements of each fragment before its publication, so nothing has to wait.
            (true, false, [44, 60], 128),
        ] {
            let definition = if mask {
                scale_rows::definition::<1>(&left, &right).unwrap()
            } else {
                scale_rows::definition::<0>(&left, &right).unwrap()
            };
            let body = definition.body().entry_region_ref();
            let product = body.instructions()[2].outputs()[0];
            let [.., conversion, _] = body.instructions() else { unreachable!() };
            let conversion = conversion.outputs()[0];
            let reduction = |expected| {
                body.instructions()
                    .iter()
                    .find(|instruction| {
                        matches!(
                            instruction.operation(),
                            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Reduce(reduce)))
                                if reduce.kind() == expected
                        )
                    })
                    .unwrap()
                    .outputs()[0]
            };
            let (factor, sum) = (reduction(ReductionKind::Max), reduction(ReductionKind::Sum));
            let mut rows =
                Rows::new(body, 128, vec![product], Some(conversion), Some(factor), &[], &[], &[sum]).unwrap();
            rows.updates = take(&mut rows.stores);

            let context = Context::new();
            let location = context.unknown_location();
            let index = context.index_type().as_ref();
            let dimensions = [VectorTypeDimension::Fixed(128)];
            let vector = context.vector_type(context.float32_type(), &dimensions, location).unwrap();
            let mut block = context.block(&[(index, location), (index, location), (vector.as_ref(), location)]);
            let mut lowering =
                lowering(&context, block.argument(0).unwrap().as_ref(), block.argument(1).unwrap().as_ref());
            lowering.row_reduction = RowReduction::Eight;
            let inputs = [(product, block.argument(2).unwrap().as_ref())];
            assert_eq!(lowering.prove_fragment_rows(&mut block, body, &rows, &inputs).unwrap().is_some(), mask);

            let count = |block: &DetachedBlock<'_, '_>, name: &str| {
                block
                    .operations()
                    .unwrap()
                    .filter(|operation| operation.as_ref().unwrap().name().as_str() == Ok(name))
                    .count()
            };
            let start = count(&block, "arith.select");
            let mut steps = Vec::new();
            let updates = lowering
                .fragment_rows(&mut block, body, &rows, &inputs, 96, None, proven, |block, step| {
                    let step = match step {
                        RowStep::Factor(_) => "factor".to_string(),
                        RowStep::Fragment { first, elements } => format!("{first}..{}", first + elements.len()),
                        RowStep::Published => "published".to_string(),
                    };
                    steps.push((step, count(block, "arith.addf")));
                    Ok(())
                })
                .unwrap();
            assert_eq!(updates.len(), 1);
            let mut order = vec![
                ("factor".to_string(), 0),
                ("0..96".to_string(), expected[0]),
                ("96..128".to_string(), expected[1]),
            ];
            order.extend((proven || !mask).then(|| ("published".to_string(), 0)));
            assert_eq!(steps, order);
            assert_eq!(count(&block, "arith.addf"), 60 + 5);
            assert_eq!(count(&block, "arith.select") - start, selections);
        }
    }

    #[test]
    fn test_lowering_compute_rows() {
        let left = ArrayType::new_static(DataType::BF16, [128, 32]);
        let right = ArrayType::new_static(DataType::BF16, [32, 128]);
        let definition = subtract_sum::definition::<0>(&left, &right).unwrap();
        let rows = plan(&definition).unwrap();

        let context = Context::new();
        let location = context.unknown_location();
        let index = context.index_type().as_ref();
        let dimensions = [VectorTypeDimension::Fixed(128)];
        let vector = context.vector_type(context.float32_type(), &dimensions, location).unwrap();
        let mut block = context.block(&[(index, location), (index, location), (vector.as_ref(), location)]);
        let lowering = lowering(&context, block.argument(0).unwrap().as_ref(), block.argument(1).unwrap().as_ref());
        let input = block.argument(2).unwrap().as_ref();
        let body = definition.body().entry_region_ref();
        let values = lowering
            .compute_rows(&mut block, body, &rows, lowering.thread, vec![(rows.products[0], input)], |_| Ok(None))
            .unwrap();

        // The last column rounds together with its neighbor, after subtracting the same sum from both.
        let last = producer(producer(values.left().unwrap()).operand_value(1).unwrap());
        assert_eq!(last.name().as_str(), Ok("llvm.extractelement"));
        assert_eq!(integer_constant(last.operand_value(1).unwrap()), 1);
        let converted = producer(last.operand_value(0).unwrap());
        assert_eq!(converted.name().as_str(), Ok("arith.truncf"));
        let pair = producer(converted.operand_value(0).unwrap());
        let column = producer(pair.operand_value(1).unwrap());
        let difference = producer(column.operand_value(0).unwrap());
        assert_eq!(difference.name().as_str(), Ok("arith.subf"));
        let sums = producer(difference.operand_value(1).unwrap());
        assert_eq!(sums.operand_value(1).unwrap(), values.factor().unwrap());
        assert_eq!(producer(sums.operand_value(0).unwrap()).operand_value(1).unwrap(), values.factor().unwrap());

        // Follow the carried value back to the identity. A tree reduction would round different partial sums.
        let mut total = values.factor().unwrap();
        for column in (0..128).rev() {
            let addition = producer(total);
            assert_eq!(addition.name().as_str(), Ok("arith.addf"));
            let value = producer(addition.operand_value(1).unwrap());
            assert_eq!(value.operand_value(0).unwrap(), input);
            assert_eq!(integer_constant(value.operand_value(1).unwrap()), column);
            total = addition.operand_value(0).unwrap();
        }
        assert_eq!(integer_constant(producer(total).operand_value(0).unwrap()), 0);
    }

    #[test]
    fn test_lowering_compute_rows_before_quantization() {
        /// Combines two projections with a staged factor per column and a staged offset per row.
        #[kernel(crate = "ryft_kernels")]
        fn coefficients(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[input(data_type = F32, rank = 2)] factors: &Array,
            #[input(data_type = F32, rank = 2)] offsets: &Array,
            #[output(data_type = F32, shape = [128, 32])] output: &mut Array,
        ) {
            let matrix = left.load();
            let weights = right.load();
            let first = matrix.dot::<f32>(weights);
            let second = matrix.dot::<f32>(weights.transpose([1, 0]));
            let columns = factors.tiles([32, 1]).pad(1.0);
            let rows = offsets.tiles([1, 128]).pad(0.0);
            let scaled = first * columns.load([0, 0]).transpose([1, 0]);
            let shifted = first + rows.load([0, 0]).reshape([128, 1]);
            output.store(scaled * (second - shifted));
        }

        let left = ArrayType::new_static(DataType::BF16, [128, 32]);
        let right = ArrayType::new_static(DataType::BF16, [32, 32]);
        let factors = ArrayType::new_static(DataType::F32, [32, 1]);
        let offsets = ArrayType::new_static(DataType::F32, [1, 128]);
        let definition = coefficients::definition(&left, &right, &factors, &offsets).unwrap();
        let body = definition.body().entry_region_ref();
        let [_, _, first, _, second, .., write] = body.instructions() else { unreachable!() };
        let products = vec![first.outputs()[0], second.outputs()[0]];
        let loads = body
            .instructions()
            .iter()
            .filter(|instruction| matches!(instruction.operation(), KernelOperation::TileLoad(_)))
            .map(|load| load.outputs()[0])
            .collect::<Vec<_>>();
        let rows = Rows::new(body, 32, products, Some(write.inputs()[1]), None, &[], &loads, &[]).unwrap();

        let context = Context::new();
        let location = context.unknown_location();
        let index = context.index_type().as_ref();
        let dimensions = [VectorTypeDimension::Fixed(64)];
        let vector = context.vector_type(context.float32_type(), &dimensions, location).unwrap();
        let mut block = context.block(&[(index, location), (index, location), (vector.as_ref(), location)]);
        let lowering = lowering(&context, block.argument(0).unwrap().as_ref(), block.argument(1).unwrap().as_ref());
        let input = block.argument(2).unwrap().as_ref();
        let columns = lowering.integer(&mut block, 32, 0).unwrap();
        let offsets = lowering.integer(&mut block, 32, 128).unwrap();
        let inputs = vec![(loads[0], columns), (loads[1], offsets)];
        let values = lowering
            .compute_rows(&mut block, body, &rows, lowering.thread, inputs, |_| Ok(Some(input)))
            .unwrap();

        // The last coefficient uses the last element of each half without rounding either projection.
        let multiply = producer(producer(values.left().unwrap()).operand_value(1).unwrap());
        let scaled = producer(multiply.operand_value(0).unwrap());
        let last = producer(multiply.operand_value(1).unwrap());
        assert_eq!(last.name().as_str(), Ok("llvm.extractelement"));
        assert_eq!(integer_constant(last.operand_value(1).unwrap()), 1);
        let difference = producer(last.operand_value(0).unwrap());
        assert_eq!(difference.name().as_str(), Ok("arith.subf"));
        let pair = producer(difference.operand_value(0).unwrap());
        let first = producer(scaled.operand_value(0).unwrap());
        let second = producer(pair.operand_value(1).unwrap());
        assert_eq!(integer_constant(first.operand_value(1).unwrap()), 31);
        assert_eq!(integer_constant(second.operand_value(1).unwrap()), 63);
    }

    #[test]
    fn test_lowering_all_columns_wrapping_addition() {
        /// Uses the same column mask before and after a row reduction. The column indices wrap halfway through the row.
        #[kernel(crate = "ryft_kernels")]
        fn select_columns(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[output(data_type = BF16, shape = [128, 32])] output: &mut Array,
        ) {
            let product = left.load().dot::<f32>(right.load());
            let columns = (iota::<u32>(32) + 4_294_967_280u32).broadcast([128, 32], [1]);
            let values = select(columns == 0u32, product, 0.0);
            let keep = columns < 20u32;
            let sum = select(keep, values, 0.0).sum_keep_dims([1]);
            output.store(select(keep, product - sum, 0.0) as bf16);
        }

        let left = ArrayType::new_static(DataType::BF16, [128, 32]);
        let right = ArrayType::new_static(DataType::BF16, [32, 32]);
        let definition = select_columns::definition(&left, &right).unwrap();
        let body = definition.body().entry_region_ref();
        let [_, _, product, .., conversion, _] = body.instructions() else { unreachable!() };
        let rows = Rows::new(body, 32, product.outputs().to_vec(), Some(conversion.outputs()[0]), None, &[], &[], &[])
            .unwrap();
        let predicate = rows.predicate.unwrap();

        // Only the ordering comparison needs a correction when one input wraps.
        assert!(rows.relative[predicate.index()]);
        assert_eq!(rows.relative.iter().filter(|&&relative| relative).count(), 1);
        assert_eq!(rows.direct_widths(body, predicate)[predicate.index()], 0);

        let context = Context::new();
        let location = context.unknown_location();
        let index = context.index_type().as_ref();
        let mut block = context.block(&[(index, location), (index, location)]);
        let lowering = lowering(&context, block.argument(0).unwrap().as_ref(), block.argument(1).unwrap().as_ref());
        let vote = lowering.all_columns(&mut block, body, &rows, &[], lowering.thread).unwrap().unwrap();
        let compare = producer(producer(vote).operand_value(1).unwrap());
        let upper = producer(compare.operand_value(0).unwrap());

        // The last column wraps to 15. Using it as the maximum would incorrectly select every column.
        assert_eq!(upper.name().as_str(), Ok("arith.select"));
        assert_eq!(integer_constant(upper.operand_value(1).unwrap()), -1);
        let overflow = producer(upper.operand_value(0).unwrap());
        assert_eq!(
            overflow.integer_attribute("predicate").unwrap().signless_value(),
            IntegerComparisonPredicate::UnsignedLessThan as i64,
        );
        assert_eq!(overflow.operand_value(0).unwrap(), upper.operand_value(2).unwrap());
        assert_eq!(integer_constant(overflow.operand_value(1).unwrap()), 31);
    }

    #[test]
    fn test_lowering_all_columns_staged_rows() {
        /// The two selections share a predicate, but each lane compares a different row.
        #[kernel(crate = "ryft_kernels")]
        fn select_rows(
            #[input(data_type = U32, rank = 2)] indices: &Array,
            #[output(data_type = BF16, shape = [128, 32])] output: &mut Array,
        ) {
            let tiles = indices.tiles([128, 32]).pad(0);
            let columns = tiles.load([0, 0]);
            let keep = columns < 20u32;
            let values = columns as f32;
            let sum = select(keep, values, 0.0).sum_keep_dims([1]);
            output.store(select(keep, values - sum, 0.0) as bf16);
        }

        let definition = select_rows::definition(&ArrayType::new_static(DataType::U32, [128, 32])).unwrap();
        let body = definition.body().entry_region_ref();
        let load = body
            .instructions()
            .iter()
            .find(|instruction| matches!(instruction.operation(), KernelOperation::TileLoad(_)))
            .unwrap();
        let [.., conversion, _] = body.instructions() else { unreachable!() };
        let rows = Rows::new(body, 32, vec![], Some(conversion.outputs()[0]), None, &[], load.outputs(), &[]).unwrap();
        assert!(rows.predicate.is_some());

        let context = Context::new();
        let location = context.unknown_location();
        let index = context.index_type().as_ref();
        let mut block = context.block(&[(index, location), (index, location)]);
        let lowering = lowering(&context, block.argument(0).unwrap().as_ref(), block.argument(1).unwrap().as_ref());
        let address = lowering.integer(&mut block, 32, 0).unwrap();
        let inputs = [(load.outputs()[0], address)];
        assert!(lowering.all_columns(&mut block, body, &rows, &inputs, lowering.thread).unwrap().is_none());
    }

    #[test]
    fn test_lowering_compare_columns() {
        let context = Context::new();
        let location = context.unknown_location();
        let index = context.index_type().as_ref();
        let mut block = context.block(&[(index, location), (index, location)]);
        let lowering = lowering(&context, block.argument(0).unwrap().as_ref(), block.argument(1).unwrap().as_ref());
        let last = lowering.integer(&mut block, 32, u64::from(u32::MAX)).unwrap();
        let zero = lowering.integer(&mut block, 32, 0).unwrap();
        let columns = [last, zero];

        // Both columns serve as bounds so each subtraction wraps independently. Equality distinguishes the
        // strict comparisons from the inclusive ones.
        let mut results = Vec::new();
        let mut expected = Vec::new();
        for (direction, comparisons) in [
            (ComparisonDirection::LessThan, [false, true, false, false]),
            (ComparisonDirection::LessThanOrEqual, [true, true, false, true]),
            (ComparisonDirection::GreaterThan, [false, false, true, false]),
            (ComparisonDirection::GreaterThanOrEqual, [true, false, true, true]),
        ] {
            expected.extend(comparisons);
            for bound in columns {
                results.extend(lowering.compare_columns(&mut block, &columns, bound, direction).unwrap());
            }
        }

        // Fold the emitted arithmetic to check its results independently of the order of the XOR inputs.
        let predicate = context.signless_integer_type(1).as_ref();
        let attributes = FuncAttributes {
            arguments: vec![index.into(), index.into()],
            results: vec![predicate.into(); results.len()],
            ..Default::default()
        };
        block.append_operation(func::r#return(&results, location).unwrap()).unwrap();
        let module = context.module(location).unwrap();
        let function = func::func("compare", attributes, block.try_into().unwrap(), location).unwrap();
        module.body().unwrap().append_operation(function).unwrap();
        let mut manager = context.pass_manager().unwrap();
        manager.add_pass(builtin::create_transforms_canonicalizer_pass().unwrap());
        assert!(manager.run(&module.as_operation().unwrap()).is_success());

        let [result] = named_operations(&module, "func.return");
        let values = result.operand_values().map(|value| integer_constant(value.unwrap()) != 0).collect::<Vec<_>>();
        assert_eq!(values, expected);
    }

    #[test]
    fn test_lowering_reassociate_row() {
        let context = Context::new();
        let location = context.unknown_location();
        let index = context.index_type().as_ref();
        let element = context.float32_type().as_ref();
        let mut inputs = vec![(index, location); 2];
        inputs.extend([(element, location); 128]);
        let mut block = context.block(&inputs);
        let mut lowering = lowering(&context, block.argument(0).unwrap().as_ref(), block.argument(1).unwrap().as_ref());
        let row = (2..130).map(|i| block.argument(i).unwrap().as_ref()).collect::<Vec<_>>();

        // Both reductions pair adjacent residues after all columns of each stride-four stream.
        lowering.row_reduction = RowReduction::Four;
        for (kind, name) in [(ReductionKind::Sum, "arith.addf"), (ReductionKind::Max, "arith.maximumf")] {
            let value = lowering.reassociate_row(&mut block, kind, &row).unwrap();
            let root = producer(value).operand_value(1).unwrap();
            let mut partials = vec![root];
            for _ in 0..2 {
                partials = partials
                    .into_iter()
                    .flat_map(|value| {
                        let operation = producer(value);
                        assert_eq!(operation.name().as_str(), Ok(name));
                        [operation.operand_value(0).unwrap(), operation.operand_value(1).unwrap()]
                    })
                    .collect();
            }
            for group in row[4..].rchunks_exact(4) {
                for (partial, &column) in partials.iter_mut().zip(group) {
                    let operation = producer(*partial);
                    assert_eq!(operation.name().as_str(), Ok(name));
                    assert_eq!(operation.operand_value(1).unwrap(), column);
                    *partial = operation.operand_value(0).unwrap();
                }
            }
            assert_eq!(partials, row[..4]);
        }

        lowering.row_reduction = RowReduction::Eight;

        // Each maximum visits columns with a common remainder modulo eight. The final three levels combine neighbors.
        let maximum = lowering.reassociate_row(&mut block, ReductionKind::Max, &row).unwrap();
        let mut maxima = vec![producer(maximum).operand_value(1).unwrap()];
        for _ in 0..3 {
            maxima = maxima
                .into_iter()
                .flat_map(|value| {
                    let operation = producer(value);
                    assert_eq!(operation.name().as_str(), Ok("arith.maximumf"));
                    [operation.operand_value(0).unwrap(), operation.operand_value(1).unwrap()]
                })
                .collect();
        }
        for group in row[8..].rchunks_exact(8) {
            for (maximum, &column) in maxima.iter_mut().zip(group) {
                let operation = producer(*maximum);
                assert_eq!(operation.operand_value(1).unwrap(), column);
                *maximum = operation.operand_value(0).unwrap();
            }
        }
        assert_eq!(maxima, row[..8]);

        // The two scalar inputs of the last addition must come from the same pair. Walk the paired tree back to the
        // four independent accumulators and check every column of every pair in reverse order.
        let sum = lowering.reassociate_row(&mut block, ReductionKind::Sum, &row).unwrap();
        let identity = producer(sum);
        assert_eq!(integer_constant(producer(identity.operand_value(0).unwrap()).operand_value(0).unwrap()), 0);
        let scalar = producer(identity.operand_value(1).unwrap());
        let [even, odd] = [0, 1].map(|i| producer(scalar.operand_value(i).unwrap()));
        assert_eq!(integer_constant(even.operand_value(1).unwrap()), 0);
        assert_eq!(integer_constant(odd.operand_value(1).unwrap()), 1);
        assert_eq!(even.operand_value(0).unwrap(), odd.operand_value(0).unwrap());
        let pair = producer(even.operand_value(0).unwrap());
        for i in 0..4 {
            let half = producer(pair.operand_value(i / 2).unwrap());
            let mut partial = half.operand_value(i % 2).unwrap();
            for group in (0..16).rev() {
                let mut columns = partial;
                if group > 0 {
                    let addition = producer(partial);
                    assert_eq!(addition.name().as_str(), Ok("arith.addf"));
                    columns = addition.operand_value(1).unwrap();
                    partial = addition.operand_value(0).unwrap();
                }
                let high = producer(columns);
                let low = producer(high.operand_value(0).unwrap());
                let start = 8 * group + 2 * i;
                assert_eq!(low.operand_value(1).unwrap(), row[start]);
                assert_eq!(high.operand_value(1).unwrap(), row[start + 1]);
            }
        }
    }
}
