//! Register values between matrix products. Each computation thread owns the same row of every projection.
//!
//! Walk back from the accumulating product's input and the loop updates to find the elements the thread needs. A single
//! register holds a uniform scalar or the thread's own row statistic. A full row holds consecutive columns of a product
//! or a read-only tile. A staged tile can also hold a different row for each thread, possibly after a chain of shape
//! changes. Keep the original instructions and their evaluation order.

use ryft_core::{
    Array, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayMemberType, ArrayOperation, AtomId, ComparisonDirection,
    DataType, ReductionKind, RegionRef, Typed,
};
use ryft_kernels::{KernelExtension, KernelOperation};
use ryft_mlir::dialects::arith::IntegerComparisonPredicate;
use ryft_mlir::dialects::builtin::VectorTypeDimension;
use ryft_mlir::dialects::{arith, llvm, scf};
use ryft_mlir::{Block, DetachedBlock, Operation, Type, TypeRef, UnknownLocationRef, Value};

use crate::kernels::gpu::Error;
use crate::kernels::gpu::lowering::arrays::{
    element_bits, integer_predicate, is_pointwise, one_bits, reduction_identity, splat,
};
use crate::kernels::gpu::lowering::module::element_type;
use crate::kernels::gpu::lowering::{KernelValue, Lowering, append, shape};

/// Per-thread storage for the live part of the source region.
pub(super) struct Rows {
    /// Number of elements each thread needs per body atom. Zero skips the atom and one selects a scalar.
    widths: Vec<usize>,

    /// Equal-width projections in column order within a single tensor memory load. Empty if the rows come from staged
    /// inputs.
    products: Vec<AtomId>,

    /// Left-hand side input to the accumulating product, before block quantization if needed.
    left: Option<AtomId>,

    /// Arrays whose rows the loop stores, in store order. Each lane writes its own consecutive elements.
    stores: Vec<AtomId>,

    /// Arrays read directly from a staged tile in which every lane has its own row.
    staged: Vec<(AtomId, StagedRow)>,

    /// Scalar applied to this row of the running sum before the update, if the loop rescales the sum.
    factor: Option<AtomId>,

    /// Body outputs that replace the row scalars together at the end of each iteration, in carry order.
    updates: Vec<AtomId>,

    /// Shared comparison whose bounds can let a warp skip the same predicate at several selections.
    predicate: Option<AtomId>,

    /// Ordered comparisons of consecutive unsigned columns that can use offsets from the first column.
    relative: Vec<bool>,

    /// Estimated scalar work after unrolling reductions and repeating the predicate at each selection.
    work: usize,
}

impl Rows {
    /// Declines layouts that need a different row, an unstaged input or incompatible indexing of the same value.
    /// `available` lists the staged tiles, table entries and invariant rows supplied to the computation warps.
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
        if products.iter().any(|&product| dimensions(product).as_deref() != Some(&[128, columns])) {
            return None;
        }

        let mut widths = vec![0; body.atoms().len()];
        if let Some(left) = left {
            if dimensions(left)? != [128, columns]
                || !matches!(array(left)?.data_type(), DataType::F16 | DataType::BF16 | DataType::F32)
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
                    [128] | [128, 1] => break 1,
                    &[128, width] if width == columns => break width,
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

            let bits = array(value)?.data_type().bit_width();
            if !matches!(bits, 16 | 32) || width > 1 && !(bits * width).is_multiple_of(128) {
                return None;
            }

            require_width(&mut widths, value, width)?;

            stores.push(value);
        }

        let candidates = staged_rows(body, available, columns);
        let mut selected = Vec::new();

        let mut updates = Vec::with_capacity(carries.len());
        for &position in carries {
            let update = body.output_ids()[position];
            if !matches!(dimensions(update)?.as_slice(), [128] | [128, 1]) {
                return None;
            }
            updates.push(update);
        }

        for &output in updates.iter().chain(&factor) {
            require_width(&mut widths, output, 1)?;
        }

        let mut work = 0usize;
        let mut selections = vec![0usize; widths.len()];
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

            // Every lane has its own elements of this array in the slot, so none of its producers need evaluation.
            if let Some(&(_, row)) = candidates.iter().find(|(atom, row)| atom == output && row.width == width) {
                selected.push((*output, row));
                continue;
            }

            let inputs = instruction.inputs();
            match instruction.operation() {
                KernelOperation::TileLoad(_) if available.contains(output) => {
                    // The table entry is a scalar. Other staged inputs supply one contiguous row to every lane.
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
                        [size] => *size == width || *size == 128 && width == 1,
                        [1 | 128, size] => *size == width,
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
                            if reduction.axes() == [1] && width == 1 && dimensions(inputs[0])? == [128, columns] =>
                        {
                            require_width(&mut widths, inputs[0], columns)?;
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
                            if width == columns && matches!(operation, ArrayOperation::Select(_)) {
                                selections[inputs[0].index()] += 1;
                            }

                            if width == columns
                                && selections[output.index()] > 1
                                && let ArrayOperation::Compare(compare) = operation
                                && !matches!(
                                    compare.direction(),
                                    ComparisonDirection::Equal | ComparisonDirection::NotEqual,
                                )
                                && array(inputs[0])?.data_type() == DataType::U32
                            {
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
                            && matches!(array.static_shape()?.dimensions(), [128] | [128, 1])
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

        // Translate each bound once and correct each comparison for wrapping subtraction.
        let relative = Self::relative_comparisons(body, &widths)?;
        let comparisons = relative.iter().filter(|&&relative| relative).count();
        work = work.checked_add(comparisons.checked_mul(2 + 4 * columns)?)?;

        // Bound the cost of materializing the predicate separately at each selection.
        if let Some(predicate) = predicate {
            work = work.checked_mul(selections[predicate.index()])?;
        }

        Some(Self { widths, products, left, stores, staged: selected, factor, updates, predicate, relative, work })
    }

    /// Charges each scalar evaluation, including the unrolled steps of a row reduction.
    pub(super) fn work(&self) -> usize {
        self.work
    }

    /// Recognizes shifted column indices compared with one bound per row. Translating arbitrary inputs to a
    /// common origin would add work without eliminating any per-column arithmetic.
    fn relative_comparisons<Extension: KernelExtension>(
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        widths: &[usize],
    ) -> Option<Vec<bool>> {
        #[derive(Copy, Clone)]
        enum Columns {
            Uniform,
            Index,
            Shifted,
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

    /// Both selection inputs come from the enclosing block. Omit the predicate and its producers unless another output
    /// still reads them. All remaining readers keep their original column indices.
    fn direct_widths<Extension: KernelExtension>(
        &self,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        predicate: AtomId,
    ) -> Vec<usize> {
        let mut widths = vec![0; self.widths.len()];
        for &root in self.left.iter().chain(&self.factor).chain(&self.updates).chain(&self.stores) {
            widths[root.index()] = self.widths[root.index()];
        }

        for instruction in body.instructions().iter().rev() {
            let [output] = instruction.outputs() else { continue };
            if widths[output.index()] == 0
                || self.products.contains(output)
                || self.staged.iter().any(|(atom, _)| atom == output)
            {
                continue;
            }

            let inputs = instruction.inputs();
            let selected = matches!(
                instruction.operation(),
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Select(_))),
            ) && inputs[0] == predicate;

            for id in if selected { &inputs[1..] } else { inputs } {
                widths[id.index()] = self.widths[id.index()];
            }
        }

        widths
    }
}

impl<'c, 't> Lowering<'c, 't> {
    /// Shares the row arithmetic between both paths of a selection. Only the predicate needs a separate block.
    /// The caller packs the completed rows and replaces the loop state only after all readers have finished.
    pub(super) fn compute_rows<Extension: KernelExtension>(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        rows: &Rows,
        inputs: &[(AtomId, KernelValue<'c, 't>)],
    ) -> Result<RowValues<'c, 't>, Error> {
        let all = self.all_columns(block, body, rows, inputs)?;
        let mut values = vec![Vec::new(); rows.widths.len()];
        let direct = rows.predicate.zip(all).map(|(predicate, _)| rows.direct_widths(body, predicate));
        let widths = direct.as_deref().unwrap_or(&rows.widths);

        self.evaluate_rows(block, body, rows, inputs, widths, &mut values, all)?;

        let data_type = |id: AtomId| body.atoms()[id.index()].r#type().as_array_type().unwrap().data_type();
        let mut pack = |id: AtomId| {
            let row = &values[id.index()];
            if row.len() == 1 { Ok(row[0]) } else { self.row_vector(block, row, data_type(id)) }
        };
        let left = rows.left.map(&mut pack).transpose()?;
        let stores = rows.stores.iter().map(|&id| pack(id)).collect::<Result<_, _>>()?;
        let factor = rows.factor.map(|id| values[id.index()][0]);
        let updates = rows.updates.iter().map(|id| values[id.index()][0]).collect();

        Ok(RowValues { left, factor, updates, stores })
    }

    /// Collects the elements of a row in one register vector.
    fn row_vector(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        row: &[KernelValue<'c, 't>],
        data_type: DataType,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let element = element_type(self.mlir_context, data_type)?;
        let dimensions = [VectorTypeDimension::Fixed(row.len())];
        let vector = self.mlir_context.vector_type(element, &dimensions, self.location)?;
        let mut result = append(block, llvm::undef(vector, self.location)?)?;
        for (column, &value) in row.iter().enumerate() {
            let index = self.integer(block, 32, column as u64)?;
            result = append(block, llvm::insert_element(result, value, index, vector.as_ref(), self.location)?)?;
        }
        Ok(result)
    }

    /// Reads the current lane's elements of a staged tile. Consecutive elements share wide loads. The columns of a
    /// transposed tile need one load each, and the lanes of a warp then read neighboring elements.
    fn staged_row(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        address: KernelValue<'c, 't>,
        row: StagedRow,
        data_type: DataType,
    ) -> Result<Vec<KernelValue<'c, 't>>, Error> {
        let location = self.location;
        let bytes = data_type.bit_width() / 8;
        let element = element_type(self.mlir_context, data_type)?;
        let period = self.index(block, row.period)?;
        let lane = append(block, arith::remui(self.thread, period, location)?)?;
        let group = append(block, arith::divui(self.thread, period, location)?)?;
        let lane_bytes = self.index(block, row.lane * bytes)?;
        let group_bytes = self.index(block, row.group * bytes)?;
        let start = append(block, arith::muli(group, group_bytes, location)?)?;
        let start = self.row_major_index(block, lane, lane_bytes, start)?;
        let start = append(block, arith::index_castui(start, self.mlir_context.signless_integer_type(32), location)?)?;
        let base = append(block, arith::addi(address, start, location)?)?;

        let mut values = Vec::with_capacity(row.width);
        if row.width > 1 && row.stride == 1 {
            let alignment = [row.lane * bytes, row.group * bytes, 16]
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
                let address = self.add_offset(block, base, column * row.stride * bytes)?;
                let pointer = self.shared_pointer_at(block, address)?;
                values.push(append(block, llvm::load(pointer, element, Some(bytes as i64), false, location)?)?);
            }
        }

        Ok(values)
    }

    /// Proves a repeated comparison true for a whole warp. For example, `max(x) < min(y)` implies `x < y` in every
    /// column. If the intervals overlap, evaluate the original predicate at every column.
    fn all_columns<Extension: KernelExtension>(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        rows: &Rows,
        inputs: &[(AtomId, KernelValue<'c, 't>)],
    ) -> Result<Option<KernelValue<'c, 't>>, Error> {
        let Some(predicate) = rows.predicate else { return Ok(None) };
        let location = self.location;
        let word = self.mlir_context.signless_integer_type(32);

        let data_type =
            |id: AtomId| body.atoms()[id.index()].r#type().as_array_type().ok().map(|array| array.data_type());

        let zero = self.integer(block, 32, 0)?;
        let maximum = self.integer(block, 32, u64::from(u32::MAX))?;

        let mut bounds = vec![None; rows.widths.len()];
        let mut sufficient = vec![None; rows.widths.len()];
        // A bound on the first row says nothing about rows that other lanes read from the same tile.
        for &(id, input) in inputs {
            let width = rows.widths[id.index()];
            if width == 0 || rows.staged.iter().any(|(atom, _)| *atom == id) {
                continue;
            } else if width == 1 {
                bounds[id.index()] = Some((input, input));
            } else if width > 1 && width.is_multiple_of(32) && data_type(id) == Some(DataType::U32) {
                bounds[id.index()] = Some(self.shared_row_bounds(block, input, width, zero, maximum)?);
            }
        }

        for &(id, row) in &rows.staged {
            if row.width == 1 && data_type(id) == Some(DataType::U32) {
                let &(_, address) = inputs.iter().find(|(atom, _)| *atom == row.load).unwrap();
                let value = self.staged_row(block, address, row, DataType::U32)?[0];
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
                        let row = append(block, arith::index_castui(self.thread, word, location)?)?;
                        Some((row, row))
                    }
                }
                ArrayOperation::Select(_)
                    if width > 1
                        && let (Some(condition), Some((low, high))) = (sufficient[inputs[0].index()], input(1)) =>
                {
                    let lower = append(block, arith::select(condition, low, zero, location)?)?;
                    let upper = append(block, arith::select(condition, high, maximum, location)?)?;
                    Some((lower, upper))
                }
                ArrayOperation::Add(_)
                    if width > 1
                        && let (Some((low, high)), Some((other_low, other_high))) = (input(0), input(1)) =>
                {
                    // Unsigned addition is monotone only when the upper endpoints add without wrapping.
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
                    let value =
                        self.scalar(block, operation, data_type(inputs[0]).unwrap(), DataType::U32, &arguments)?;
                    Some((value, value))
                }
                _ => None,
            };

            bounds[output.index()] = result;
        }

        Ok(None)
    }

    /// Splits a staged row across the warp. Every lane would otherwise read this same row in its entirety.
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
        let mask = self.integer(block, 32, 31)?;
        let lane = append(block, arith::andi(thread, mask, location)?)?;
        let stride = self.integer(block, 32, 4)?;
        let offset = append(block, arith::muli(lane, stride, location)?)?;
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

    /// Emits the instructions with non-zero widths in source order. A selection can reuse the enclosing values and
    /// evaluate just its predicate and selected elements in a fallback block. That block receives no further guard.
    fn evaluate_rows<Extension: KernelExtension>(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        rows: &Rows,
        captures: &[(AtomId, KernelValue<'c, 't>)],
        widths: &[usize],
        values: &mut [Vec<KernelValue<'c, 't>>],
        all: Option<KernelValue<'c, 't>>,
    ) -> Result<(), Error> {
        let array = |id: AtomId| body.atoms()[id.index()].r#type().as_array_type().unwrap().clone();

        let location = self.location;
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
            let element = element_type(self.mlir_context, data_type)?;
            let (row, offset) = if let Some(index) = rows.products.iter().position(|&product| product == id) {
                (input, index * width)
            } else {
                // Every lane reads the same row. A single aligned vector lets the backend use wide shared loads.
                let pointer = self.shared_pointer_at(block, input)?;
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
            if widths[id.index()] != 0 {
                let &(_, address) = captures.iter().find(|(atom, _)| *atom == row.load).unwrap();
                values[id.index()] = self.staged_row(block, address, row, array(id).data_type())?;
            }
        }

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
                                    let coordinate = self.index(block, column)?;
                                    row.push(self.iota(block, coordinate, data_type)?);
                                }
                                row
                            } else {
                                let coordinate =
                                    if dimensions[axis] == 1 { self.index(block, 0)? } else { self.thread };
                                vec![self.iota(block, coordinate, data_type)?; width]
                            }
                        }
                        ArrayOperation::Select(_)
                            if Some(inputs[0]) == rows.predicate
                                && let Some(all) = all =>
                        {
                            // Keep the predicate local to the fallback. Retaining a wide row of booleans across other
                            // operations would keep those registers live even on the direct path.
                            let mut direct =
                                self.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
                            let selected = broadcast(input(1), width);

                            direct.append_operation(scf::r#yield(&selected, location)?)?;

                            let mut fallback =
                                self.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
                            let mut needed =
                                rows.widths.iter().zip(widths).map(|(&all, &direct)| all - direct).collect::<Vec<_>>();
                            needed[output.index()] = width;
                            let mut local = values.to_vec();

                            self.evaluate_rows(&mut fallback, body, rows, captures, &needed, &mut local, None)?;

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
                        ArrayOperation::Reduce(reduction) => {
                            vec![self.reduce_row(block, reduction.kind(), data_type, input(0))?]
                        }
                        ArrayOperation::Compare(compare) if rows.relative[output.index()] => {
                            self.compare_columns(block, input(0), input(1)[0], compare.direction())?
                        }
                        _ => {
                            let source = array(inputs[0]).data_type();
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

    /// Compares consecutive unsigned columns with a common bound. Subtracting the first column lets the compiler
    /// fold each offset to a constant. The order reverses exactly when one of the two subtractions wraps.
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

    /// Use exactly the scalar carry order of the ordinary lowering, including its initial identity.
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

/// Register values of one lane at the end of the row operations.
pub(super) struct RowValues<'c, 't> {
    /// Input to the accumulating product, before block quantization if needed.
    pub(super) left: Option<KernelValue<'c, 't>>,

    /// Factor applied to the running sum before the second product.
    pub(super) factor: Option<KernelValue<'c, 't>>,

    /// Row state of the next iteration in carry order.
    pub(super) updates: Vec<KernelValue<'c, 't>>,

    /// Elements written by each store.
    pub(super) stores: Vec<KernelValue<'c, 't>>,
}

/// Position of one lane's row in a staged tile, in elements. Lane `t` starts at
/// `(t / period) * group + (t % period) * lane`, and its columns are `stride` elements apart. The second level covers
/// tiles that concatenate several smaller matrices.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct StagedRow {
    /// Tile load that supplies the elements.
    load: AtomId,

    /// Number of lanes with evenly spaced rows.
    period: usize,

    /// Distance between the rows of lanes that are `period` apart.
    group: usize,

    /// Distance between the rows of neighboring lanes.
    lane: usize,

    /// Distance between the columns of a row.
    stride: usize,

    /// Number of columns.
    width: usize,
}

impl StagedRow {
    /// Recognizes the source positions of a matrix with one row per lane. Returns `None` if every lane reads the same
    /// row, which a single warp-wide access pattern already serves.
    fn new(load: AtomId, width: usize, sources: &[usize]) -> Option<Self> {
        let first = |lane: usize| sources[lane * width];
        let stride = if width > 1 { sources[1].checked_sub(sources[0])? } else { 1 };
        let lane = first(1).checked_sub(first(0))?;
        let period = (1..128).find(|&row| first(row) != first(0) + row * lane).unwrap_or(128);
        let group = if period < 128 { first(period).checked_sub(first(0))? } else { 0 };
        let row = Self { load, period, group, lane, stride, width };
        let matches = sources.iter().enumerate().all(|(index, &source)| {
            let (thread, column) = (index / width, index % width);
            source == thread / period * group + thread % period * lane + column * stride
        });
        (matches && stride != 0 && (lane, group) != (0, 0)).then_some(row)
    }
}

/// Finds the arrays with one row per lane among the staged tiles and their shape changes.
fn staged_rows<Extension: KernelExtension>(
    body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    staged: &[AtomId],
    columns: usize,
) -> Vec<(AtomId, StagedRow)> {
    let mut rows = Vec::new();
    for (index, elements) in tile_elements(body, staged, columns).iter().enumerate() {
        let Some((load, elements)) = elements else { continue };
        let array = body.atoms()[index].r#type();
        let width = match array.as_array_type().unwrap().static_dimensions().as_deref() {
            Some([128]) => 1,
            Some(&[128, width]) if width != 0 => width,
            _ => continue,
        };
        rows.extend(StagedRow::new(*load, width, elements).map(|row| (AtomId::new(index), row)));
    }
    rows
}

/// Follows the elements of each tile through shape changes. For each array that only rearranges or repeats the elements
/// of a tile, returns the tile load and the position in the tile of each element.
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

        // Shape changes here cannot reduce the element count. Avoid expanding an unrelated broadcast whose
        // result could never fit the matrix.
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

/// A view or selection can expand a row scalar without changing the column indices of an existing row.
fn broadcast<'c, 't>(input: &[KernelValue<'c, 't>], width: usize) -> Vec<KernelValue<'c, 't>> {
    if input.len() == 1 { vec![input[0]; width] } else { input.to_vec() }
}

/// Every reader must agree on whether an index selects a row or a column, even for square matrices.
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
        let RowValues { left, factor, .. } =
            lowering.compute_rows(&mut block, body, &rows, &[(rows.products[0], input)]).unwrap();

        let converted = producer(producer(left.unwrap()).operand_value(1).unwrap());
        assert_eq!(converted.name().as_str(), Ok("arith.truncf"));
        let difference = producer(converted.operand_value(0).unwrap());
        assert_eq!(difference.name().as_str(), Ok("arith.subf"));
        assert_eq!(difference.operand_value(1).unwrap(), factor.unwrap());

        // Follow the carried value back to the identity. A tree reduction would round different partial sums.
        let mut total = factor.unwrap();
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
            output.store(scaled * (second - rows.load([0, 0]).reshape([128, 1])));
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
        let inputs = [(rows.products[0], input), (rows.products[1], input), (loads[0], columns), (loads[1], offsets)];
        let values = lowering.compute_rows(&mut block, body, &rows, &inputs).unwrap();

        // The last coefficient uses the last element of each half without rounding either projection.
        let multiply = producer(producer(values.left.unwrap()).operand_value(1).unwrap());
        let scaled = producer(multiply.operand_value(0).unwrap());
        let shifted = producer(multiply.operand_value(1).unwrap());
        let first = producer(scaled.operand_value(0).unwrap());
        let second = producer(shifted.operand_value(0).unwrap());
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
        let vote = lowering.all_columns(&mut block, body, &rows, &[]).unwrap().unwrap();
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
        assert!(lowering.all_columns(&mut block, body, &rows, &[(load.outputs()[0], address)]).unwrap().is_none());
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
        let attributes = func::FuncAttributes {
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
}
