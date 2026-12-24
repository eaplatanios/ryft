//! Initial values and mapped stores for a loop whose computation threads each own a complete row.
//!
//! Each [`Initializer`] supplies a matrix or a scalar per row before the first iteration. A matrix can come from a
//! tile selected at runtime, including one stored in cells that keep a few consecutive columns together. The invariant
//! matrix and running sum stay in tensor memory until the [`Epilogue`] writes the outputs. Only complete parameter
//! windows can bypass masking. Matrix stores retain the parameter's row stride. A reshape can cross row boundaries
//! only when the entire output tile occupies one aligned, contiguous interval.

use std::borrow::Cow;
use std::collections::HashSet;
use std::ops::Range;

use ryft_core::{
    ArrayIrOperation, ArrayIrValue, ArrayMemberType, ArrayOperation, AtomId, DataType, DivOperation, Typed, ValueId,
};
use ryft_kernels::{KernelExtension, KernelOperation, KernelParameter, KernelParameterAccess, VerifiedKernel};
use ryft_mlir::dialects::builtin::VectorTypeDimension;
use ryft_mlir::dialects::{arith, llvm, vector};
use ryft_mlir::{DetachedBlock, Type, Value};

use crate::kernels::gpu::Error;
use crate::kernels::gpu::lowering::arrays::{element_bits, one_bits, splat};
use crate::kernels::gpu::lowering::memory::contiguous_tile_bytes;
use crate::kernels::gpu::lowering::pipeline::{array_literal, capture_starts};
use crate::kernels::gpu::lowering::rows::tile_elements;
use crate::kernels::gpu::lowering::{KernelValue, Lowered, Lowering, Participants, append};

/// The initial value of a matrix or a scalar per row. The entry region computes any broadcast scalar once.
pub(super) struct Initializer {
    /// Entry instructions replaced by initialization. A constant atom has no instruction. A row scalar can come
    /// from a reshaped parameter, whose flat element order is the same.
    instructions: Vec<usize>,

    /// Value to read or repeat for each row.
    source: Source,

    /// Element type before packing the row into tensor memory columns.
    data_type: DataType,

    /// Number of elements per row, or one for a row scalar.
    width: usize,
}

impl Initializer {
    /// Recognizes a uniform value or an immutable parameter read at the start of the loop chain.
    pub(super) fn new<Extension: KernelExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        atom: AtomId,
    ) -> Option<Self> {
        let entry = kernel.definition().body().entry_region_ref();
        let value = &entry.atoms()[atom.index()];
        let r#type = value.r#type();
        let array = r#type.as_array_type().ok()?;
        let data_type = array.data_type();
        let width = match array.static_shape()?.dimensions() {
            [128] | [128, 1] => 1,
            [128, width] if *width != 0 && width.is_multiple_of(32) => *width,
            _ => return None,
        };
        if width > 1 && !matches!(data_type, DataType::F32 | DataType::F16 | DataType::BF16) {
            return None;
        }

        let (instructions, source) = if let Some(ArrayIrValue::Array(array)) = value.as_constant() {
            (Vec::new(), Source::Literal(splat(array)?))
        } else {
            // A scalar produced by an earlier loop is unavailable when the resident columns are initialized.
            let (index, instruction) = entry
                .instructions()
                .iter()
                .take_while(|instruction| {
                    !matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::While(_)))
                })
                .enumerate()
                .find(|(_, instruction)| instruction.outputs() == [atom])?;
            let KernelOperation::Portable(operation) = instruction.operation() else { return None };
            let mut instructions = vec![index];
            let source = match operation {
                ArrayIrOperation::Array(ArrayOperation::Reshape(_)) if width == 1 => {
                    let (index, read) = entry.instructions()[..index]
                        .iter()
                        .enumerate()
                        .find(|(_, producer)| producer.outputs() == instruction.inputs())?;
                    let KernelOperation::Portable(ArrayIrOperation::ReferenceRead(operation)) = read.operation() else {
                        return None;
                    };
                    if !operation.transforms().is_empty() {
                        return None;
                    }
                    instructions.push(index);
                    complete_parameter(kernel, read.inputs()[0], KernelParameterAccess::ReadOnly)?;
                    Source::Parameter(read.inputs()[0])
                }
                ArrayIrOperation::Array(ArrayOperation::Reshape(_)) => {
                    let (tile, chain) = TileSource::new(kernel, atom, width)?;
                    instructions = chain;
                    Source::Tile(tile)
                }
                ArrayIrOperation::Array(ArrayOperation::Zero(_) | ArrayOperation::ZeroLike(_)) => Source::Literal(0),
                ArrayIrOperation::Array(ArrayOperation::One(_) | ArrayOperation::OneLike(_)) => {
                    Source::Literal(one_bits(data_type))
                }
                ArrayIrOperation::Array(ArrayOperation::Constant(value)) => Source::Literal(splat(value.value())?),
                ArrayIrOperation::Array(ArrayOperation::FillLike(fill)) => Source::Literal(splat(fill.value())?),
                ArrayIrOperation::Array(ArrayOperation::Broadcast(_)) => {
                    let input = instruction.inputs()[0];
                    if entry.atoms()[input.index()].r#type().as_array_type().ok()?.rank() != 0 {
                        return None;
                    }
                    Source::Scalar(input)
                }
                ArrayIrOperation::ReferenceRead(read) if read.transforms().is_empty() => {
                    let input = instruction.inputs()[0];
                    complete_parameter(kernel, input, KernelParameterAccess::ReadOnly)?;
                    Source::Parameter(input)
                }
                _ => return None,
            };
            (instructions, source)
        };

        Some(Self { instructions, source, data_type, width })
    }

    /// Returns the read-only parameter that supplies this value, if it comes from a mapped window.
    pub(super) fn parameter(&self) -> Option<AtomId> {
        match self.source {
            Source::Parameter(input) => Some(input),
            Source::Literal(_) | Source::Scalar(_) | Source::Tile(_) => None,
        }
    }

    /// Returns the entry instructions replaced by the initial register or tensor memory value.
    pub(super) fn instructions(&self) -> impl Iterator<Item = usize> {
        self.instructions.iter().copied()
    }
}

/// A row can either have a common initial value or read its own elements from a mapped window.
enum Source {
    /// Bit pattern of one element repeated across the entire array.
    Literal(u64),

    /// Entry atom holding a scalar to broadcast across all rows.
    Scalar(AtomId),

    /// Entry reference to a read-only parameter whose window contains every row.
    Parameter(AtomId),

    /// Rows of a tile at a position computed before the first loop.
    Tile(TileSource),
}

/// A `F16` or `BF16` matrix that rearranges one contiguous tile of a read-only parameter. Each lane reads its row in
/// groups of eight consecutive elements, which keeps every access aligned to 16 bytes.
struct TileSource {
    /// Entry reference to the parameter.
    reference: AtomId,

    /// Entry atoms holding the first element of the tile along each axis.
    starts: Vec<AtomId>,

    /// Extents of the tile.
    block: Vec<usize>,

    /// Bit pattern of every element of a tile outside of the parameter.
    padding: u64,

    /// Distance between the rows of neighboring lanes in elements.
    lane: usize,

    /// Position of each group of eight columns of the first row.
    groups: Vec<usize>,
}

impl TileSource {
    /// Recognizes a chain of shape changes after a tile load and returns the entry instructions that it replaces.
    fn new<Extension: KernelExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        atom: AtomId,
        width: usize,
    ) -> Option<(Self, Vec<usize>)> {
        let entry = kernel.definition().body().entry_region_ref();
        let mut chain = Vec::new();
        let mut current = atom;
        let load = loop {
            let index = entry.instructions().iter().position(|instruction| instruction.outputs() == [current])?;
            chain.push(index);
            match entry.instructions()[index].operation() {
                KernelOperation::TileLoad(load) => break load,
                KernelOperation::Portable(ArrayIrOperation::Array(
                    ArrayOperation::Reshape(_) | ArrayOperation::Transpose(_),
                )) => current = entry.instructions()[index].inputs()[0],
                _ => return None,
            }
        };

        let inputs = entry.instructions()[*chain.last()?].inputs();
        let block = load.block_shape();
        let (reference, starts) = (inputs[0], &inputs[1..=block.len()]);

        complete_parameter(kernel, reference, KernelParameterAccess::ReadOnly)?;

        let position = entry.input_ids().iter().position(|&input| input == reference)?;
        let parameter = &kernel.definition().operation().parameters()[position];
        let window = parameter.mapping().block_shape();
        let data_type = parameter.r#type().data_type();
        let shape = parameter.r#type().static_shape()?;
        let padding = array_literal(kernel.definition(), ValueId::new(entry.id(), inputs[block.len() + 1]))?;

        // A tile is either inside or outside of the parameter as a whole. Its elements must be contiguous.
        let bounds = capture_starts(entry, None);
        if !load.transforms().is_empty()
            || load.requires_runtime_assertion()
            || !matches!(data_type, DataType::F16 | DataType::BF16)
            || !shape.dimensions().last()?.is_multiple_of(8)
            || block.iter().zip(window).zip(starts).any(|((&size, &extent), start)| {
                size != 1 && (size != extent || !bounds[start.index()].is_some_and(|start| start.is_zero()))
            })
            || !block
                .iter()
                .zip(shape.dimensions())
                .skip_while(|(size, _)| **size == 1)
                .all(|(size, extent)| size == extent)
        {
            return None;
        }

        let elements = tile_elements(entry, &[current], width);
        let (_, elements) = elements[atom.index()].as_ref()?;
        let lane = elements[width].checked_sub(elements[0])?;
        let groups = elements[..width].iter().copied().step_by(8).collect::<Vec<_>>();
        let aligned = lane.is_multiple_of(8) && groups.iter().all(|group| group.is_multiple_of(8));
        let matches = elements.iter().enumerate().all(|(index, &element)| {
            let (thread, column) = (index / width, index % width);
            element == thread * lane + groups[column / 8] + column % 8
        });

        (aligned && matches).then(|| {
            let source = Self {
                reference,
                starts: starts.to_vec(),
                block: block.to_vec(),
                padding: element_bits(padding.storage_bytes()),
                lane,
                groups,
            };
            (source, chain)
        })
    }
}

/// An optional matrix result and independent stores of row values or the final counter.
pub(super) struct Epilogue {
    /// Range of entry instructions replaced by the final stores, starting just after the last loop.
    instructions: Range<usize>,

    /// Entry reference to the parameter that receives the matrix, unless the loops only store tiles.
    output: Option<AtomId>,

    /// Original row width when a reshape writes the matrix to one contiguous interval.
    reshaped_width: Option<usize>,

    /// Position of the row scalar that divides the sum before conversion, if normalization is required.
    divisor: Option<usize>,

    /// Numerator and denominator positions for each row division, in order. The quotients follow the final
    /// loop state so that a store can still read either input.
    quotients: Vec<[usize; 2]>,

    /// Destination reference and position in the final row state or its quotients for each additional store.
    statistics: Vec<(AtomId, usize)>,
}

impl Epilogue {
    /// Accepts a direct store or a row normalization followed by an optional narrowing conversion. Reshapes preserve
    /// the flat index of a contiguous matrix or row state. Every store must name a distinct write-only parameter.
    pub(super) fn new<Extension: KernelExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        sum: Option<AtomId>,
        rows: &[AtomId],
    ) -> Option<Self> {
        let entry = kernel.definition().body().entry_region_ref();
        let instructions = entry.instructions();
        let last = instructions.iter().rposition(|instruction| {
            matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::While(_)))
        })?;
        let mut positions = vec![None; entry.atoms().len()];
        for (position, row) in rows.iter().enumerate() {
            positions[row.index()] = Some(position);
        }

        let mut value = sum;
        let mut divisor = None;
        let mut converted = false;
        let mut reshaped_width = None;
        let mut output = None;
        let mut quotients = Vec::new();
        let mut statistics = Vec::new();
        let mut destinations = HashSet::new();
        for instruction in &instructions[last + 1..] {
            let KernelOperation::Portable(operation) = instruction.operation() else { return None };
            let inputs = instruction.inputs();
            let matrix = output.is_none() && value.is_some() && inputs.first().copied() == value;
            match operation {
                ArrayIrOperation::Array(ArrayOperation::Div(_))
                    if matrix && !converted && divisor.is_none() && reshaped_width.is_none() =>
                {
                    let factor = entry.atoms()[inputs[1].index()].r#type();
                    if factor.as_array_type().ok()?.static_shape()?.dimensions() != [128, 1] {
                        return None;
                    }
                    divisor = Some(positions[inputs[1].index()]?);
                    value = Some(instruction.outputs()[0]);
                }
                ArrayIrOperation::Array(ArrayOperation::Div(_)) if !matrix => {
                    // Broadcasting different row shapes can produce a matrix instead of one quotient per lane.
                    let numerator = entry.atoms()[inputs[0].index()].r#type();
                    let array = numerator.as_array_type().ok()?;
                    if numerator != entry.atoms()[inputs[1].index()].r#type()
                        || array.data_type() != DataType::F32
                        || !matches!(array.static_shape()?.dimensions(), [128] | [128, 1])
                    {
                        return None;
                    }

                    let sources = [positions[inputs[0].index()]?, positions[inputs[1].index()]?];
                    positions[instruction.outputs()[0].index()] = Some(rows.len() + quotients.len());
                    quotients.push(sources);
                }
                ArrayIrOperation::Array(ArrayOperation::ConvertElementType(conversion))
                    if matrix && !converted && !conversion.bitcast() =>
                {
                    value = Some(instruction.outputs()[0]);
                    let result = entry.atoms()[instruction.outputs()[0].index()].r#type();
                    if !matches!(result.as_array_type().ok()?.data_type(), DataType::BF16 | DataType::F16) {
                        return None;
                    }
                    converted = true;
                }
                ArrayIrOperation::Array(ArrayOperation::Reshape(reshape)) if matrix && reshaped_width.is_none() => {
                    let [_, width] = reshape.input_shape().dimensions() else { return None };
                    reshaped_width = Some(width.value()?);
                    value = Some(instruction.outputs()[0]);
                }
                ArrayIrOperation::Array(ArrayOperation::Reshape(_)) => {
                    positions[instruction.outputs()[0].index()] = Some(positions[inputs[0].index()]?);
                }
                ArrayIrOperation::ReferenceWrite(write) if write.transforms().is_empty() => {
                    let destination = inputs[0];
                    if !destinations.insert(destination) {
                        return None;
                    }
                    let parameter = complete_parameter(kernel, destination, KernelParameterAccess::WriteOnly)?;
                    if Some(inputs[1]) == value && output.is_none() {
                        if reshaped_width.is_some() {
                            contiguous_tile_bytes(parameter)?;
                        }
                        output = Some(destination);
                    } else {
                        statistics.push((destination, positions[inputs[1].index()]?));
                    }
                }
                _ => return None,
            }
        }

        if output.is_some() != sum.is_some() {
            return None;
        }

        Some(Self {
            instructions: last + 1..instructions.len(),
            output,
            reshaped_width,
            divisor,
            quotients,
            statistics,
        })
    }

    /// Returns the entry instructions replaced by the final stores.
    pub(super) fn instructions(&self) -> impl Iterator<Item = usize> {
        self.instructions.clone()
    }
}

impl<'c, 't> Lowering<'c, 't> {
    /// Writes a complete row in power-of-two groups of packed words. The caller waits once for all initial stores.
    pub(super) fn initialize_matrix(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        lane: KernelValue<'c, 't>,
        first_column: usize,
        initial: &Initializer,
        values: &[Option<Lowered<'c, 't>>],
    ) -> Result<(), Error> {
        let elements = 32 / initial.data_type.bit_width();
        let columns = initial.width / elements;
        let width = 1 << columns.trailing_zeros().min(6);
        if let Source::Tile(tile) = &initial.source {
            return self.initialize_tile(block, lane, first_column, tile, initial.data_type, values);
        }
        if let Source::Parameter(input) = initial.source {
            let window = values[input.index()].as_ref().unwrap().reference();
            let stride = self.index(block, window.strides[0])?;
            let start = self.row_major_index(block, self.thread, stride, window.offset)?;
            for column in (0..columns).step_by(width) {
                let offset = self.index(block, column * elements)?;
                let index = append(block, arith::addi(start, offset, self.location)?)?;
                let words = self.load_global_vector(block, window, index, width)?;
                self.tmem_store_vector(block, lane, first_column + column, words)?;
            }
        } else {
            let scalar = self.initialize_row(block, initial, values)?;
            let row = self.broadcast_vector(block, scalar, width * elements)?;
            let result_type = self.tmem_words(width)?;
            let packed =
                append(block, vector::bit_cast(vector::BitCastArguments { source: row, result_type }, self.location)?)?;
            for column in (0..columns).step_by(width) {
                self.tmem_store_vector(block, lane, first_column + column, packed)?;
            }
        }

        Ok(())
    }

    /// Copies this lane's row of a tile to tensor memory, or its padding if the tile lies outside of the parameter.
    fn initialize_tile(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        lane: KernelValue<'c, 't>,
        first_column: usize,
        tile: &TileSource,
        data_type: DataType,
        values: &[Option<Lowered<'c, 't>>],
    ) -> Result<(), Error> {
        let location = self.location;
        let window = values[tile.reference.index()].as_ref().unwrap().reference();
        let mut offset = window.offset;
        let mut valid = self.integer(block, 1, 1)?;
        for (axis, start) in tile.starts.iter().enumerate() {
            if tile.block[axis] != 1 {
                continue;
            }
            let Some(Lowered::Dimension(start)) = values[start.index()] else { unreachable!() };
            let extent = self.index(block, window.shape[axis])?;
            let inside = append(
                block,
                arith::cmpi(start, extent, arith::IntegerComparisonPredicate::UnsignedLessThan, location)?,
            )?;
            valid = append(block, arith::andi(valid, inside, location)?)?;
            let stride = self.index(block, window.strides[axis])?;
            offset = self.row_major_index(block, start, stride, offset)?;
        }

        // Redirect a tile outside of the parameter to its first element, which is always readable.
        let zero = self.index(block, 0)?;
        let rows = self.index(block, tile.lane)?;
        let first = self.row_major_index(block, self.thread, rows, offset)?;
        let padding = self.integer(block, 32, tile.padding | tile.padding << 16)?;
        let word = self.mlir_context.signless_integer_type(32);
        let columns = 1 << tile.groups.len().trailing_zeros().min(4);
        for (index, groups) in tile.groups.chunks(columns).enumerate() {
            let result_type = self.tmem_words(4 * columns)?;
            let mut row = append(block, llvm::undef(result_type, location)?)?;
            for (position, &group) in groups.iter().enumerate() {
                let group = self.index(block, group)?;
                let element = append(block, arith::addi(first, group, location)?)?;
                let element = append(block, arith::select(valid, element, zero, location)?)?;
                let words = self.load_global_vector(block, window, element, 4)?;
                for column in 0..4 {
                    let source = self.integer(block, 32, column as u64)?;
                    let value = append(block, llvm::extract_element(words, source, word.as_ref(), location)?)?;
                    let value = append(block, arith::select(valid, value, padding, location)?)?;
                    let destination = self.integer(block, 32, (4 * position + column) as u64)?;
                    row = append(block, llvm::insert_element(row, value, destination, result_type, location)?)?;
                }
            }

            debug_assert_eq!(data_type.bit_width(), 16);
            self.tmem_store_vector(block, lane, first_column + 4 * columns * index, row)?;
        }

        Ok(())
    }

    /// Reads one scalar for this lane, including when the first loop has no iterations.
    pub(super) fn initialize_row(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        initial: &Initializer,
        values: &[Option<Lowered<'c, 't>>],
    ) -> Result<KernelValue<'c, 't>, Error> {
        match initial.source {
            Source::Literal(bits) => self.literal(block, initial.data_type, bits),
            Source::Scalar(input) => {
                let zero = self.index(block, 0)?;
                self.load(block, values[input.index()].as_ref().unwrap().array(), zero)
            }
            Source::Parameter(input) => {
                let window = values[input.index()].as_ref().unwrap().reference();
                let (index, _) = self.address(block, window, self.thread)?;
                self.load(block, &window.buffer, index)
            }
            Source::Tile(_) => unreachable!("a tile always supplies a complete matrix"),
        }
    }

    /// Streams the result from tensor memory to the mapped output. Division precedes rounding, including on rows whose
    /// normalizer is zero. Only one thread writes a scalar counter shared by all rows.
    pub(super) fn store_outputs(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        lane: KernelValue<'c, 't>,
        first_column: usize,
        outputs: &Epilogue,
        rows: &[KernelValue<'c, 't>],
        values: &[Option<Lowered<'c, 't>>],
    ) -> Result<(), Error> {
        let mut rows = Cow::Borrowed(rows);
        let division = ArrayOperation::Div(DivOperation::new());
        for &[numerator, denominator] in &outputs.quotients {
            let inputs = [rows[numerator], rows[denominator]];
            let quotient = self.scalar(block, &division, DataType::F32, DataType::F32, &inputs)?;
            rows.to_mut().push(quotient);
        }

        if let Some(output) = outputs.output {
            let window = values[output.index()].as_ref().unwrap().reference();
            let (channels, stride) = match outputs.reshaped_width {
                Some(width) => (width, width),
                None => (window.shape[1], window.strides[0]),
            };
            let stride = self.index(block, stride)?;
            let start = self.row_major_index(block, self.thread, stride, window.offset)?;
            let data_type = window.buffer.r#type.data_type();
            let width = channels.min(64);
            let columns = width / (32 / data_type.bit_width());
            let divisor =
                outputs.divisor.map(|position| self.broadcast_vector(block, rows[position], width)).transpose()?;

            for column in (0..channels).step_by(width) {
                let mut row = self.tmem_load_vector(block, lane, first_column + column, width)?;
                if let Some(divisor) = divisor {
                    row = self.scalar(block, &division, DataType::F32, DataType::F32, &[row, divisor])?;
                }
                let packed = self.tmem_pack_vector(block, row, data_type, columns)?;
                let offset = self.index(block, column)?;
                let index = append(block, arith::addi(start, offset, self.location)?)?;
                self.store_global_vector(block, window, index, packed)?;
            }
        }

        for &(destination, position) in &outputs.statistics {
            let window = values[destination.index()].as_ref().unwrap().reference();
            if window.shape.iter().all(|&extent| extent == 1) {
                self.with_participants(block, Participants::FirstThread, |lowering, body| {
                    lowering.store(body, &window.buffer, window.offset, rows[position])
                })?;
            } else {
                let (index, _) = self.address(block, window, self.thread)?;
                self.store(block, &window.buffer, index, rows[position])?;
            }
        }

        Ok(())
    }

    /// Repeats a row scalar across the current group of columns.
    pub(super) fn broadcast_vector(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        source: KernelValue<'c, 't>,
        width: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let dimensions = [VectorTypeDimension::Fixed(width)];
        let vector = self.mlir_context.vector_type(source.r#type()?, &dimensions, self.location)?;
        append(
            block,
            vector::broadcast(vector::BroadcastArguments { source, result_type: vector.as_ref() }, self.location)?,
        )
    }
}

/// Requires a complete window on every grid point. Matrix transfers also require the outer stride to preserve the
/// 16-byte alignment of every vector. Both the tile width and the vector length are multiples of 16 bytes.
fn complete_parameter<'a, Extension: KernelExtension>(
    kernel: &'a VerifiedKernel<'_, Extension>,
    reference: AtomId,
    access: KernelParameterAccess,
) -> Option<&'a KernelParameter> {
    let parameter = parameter_window(kernel, reference, access)?;
    let array = parameter.r#type();
    if let [128, width] = parameter.mapping().block_shape()
        && *width > 1
        && !(array.static_shape()?.dimensions()[1] * array.data_type().bit_width()).is_multiple_of(128)
    {
        return None;
    }

    Some(parameter)
}

/// Returns a complete window of a direct parameter with the required access.
pub(super) fn parameter_window<'a, Extension: KernelExtension>(
    kernel: &'a VerifiedKernel<'_, Extension>,
    reference: AtomId,
    access: KernelParameterAccess,
) -> Option<&'a KernelParameter> {
    let definition = kernel.definition();
    let index = definition.body().input_ids().iter().position(|&input| input == reference)?;
    let parameter = definition.operation().parameters().get(index)?;
    let mapping = parameter.mapping();
    let array = parameter.r#type();
    let shape = array.static_shape()?;
    if parameter.access() != access || !mapping.has_complete_tiles(definition.operation().grid(), shape.dimensions()) {
        return None;
    }

    Some(parameter)
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::ArrayType;
    use ryft_kernels::KernelDefinition;
    use ryft_macros::kernel;

    use super::*;

    #[test]
    fn test_initializer_new() {
        /// A scalar can seed the whole matrix. A vector can supply a distinct value for each row.
        #[kernel(crate = "ryft_kernels")]
        fn seeds(
            #[input(data_type = F32, rank = 0)] scalar: &Array,
            #[input(data_type = F32, rank = 1)] rows: &Array,
            #[output(data_type = F32, shape = [128, 32])] output: &mut Array,
        ) {
            let uniform = scalar.load().broadcast([128, 32], []);
            let varying = rows.load().broadcast([128, 32], [0]);
            output.store(uniform + varying);
        }

        let scalar = ArrayType::scalar(DataType::F32);
        let rows = ArrayType::new_static(DataType::F32, [128]);
        let definition = seeds::definition(&scalar, &rows).unwrap();
        let kernel = definition.verify().unwrap();
        let entry = definition.body().entry_region_ref();
        let [scalar, uniform, rows, varying, ..] = entry.instructions() else { unreachable!() };

        let matrix = Initializer::new(&kernel, uniform.outputs()[0]).unwrap();
        assert_eq!(matrix.width, 32);
        assert!(matches!(matrix.source, Source::Scalar(input) if input == scalar.outputs()[0]));
        assert_eq!(matrix.parameter(), None);

        let row = Initializer::new(&kernel, rows.outputs()[0]).unwrap();
        assert_eq!(row.width, 1);
        assert_eq!(row.parameter(), Some(entry.input_ids()[1]));
        assert!(Initializer::new(&kernel, varying.outputs()[0]).is_none());
    }

    #[test]
    fn test_epilogue_new() {
        /// Returns the normalized sum, its divisor and the number of completed iterations.
        #[kernel(crate = "ryft_kernels")]
        fn normalize(
            #[input(data_type = U32, rank = 0)] limit: &Array,
            #[output(data_type = BF16, shape = [128, 32])] output: &mut Array,
            #[output(data_type = F32, shape = [1, 128])] scales: &mut Array,
            #[output(data_type = U32, shape = [])] count: &mut Array,
        ) {
            let end = limit.load();
            let mut total = zeros::<f32>([128, 32]);
            let mut scale = full::<f32>([128, 1], 1.0);
            let mut index = 0u32;
            #[bound(2)]
            while index < end {
                total += 1.0;
                scale += 1.0;
                index += 1u32;
            }

            output.store((total / scale) as bf16);
            scales.store(scale.reshape([1, 128]));
            count.store(index);
        }

        let definition = normalize::definition(&ArrayType::scalar(DataType::U32)).unwrap();
        let kernel = definition.verify().unwrap();
        let entry = definition.body().entry_region();
        let [.., division, _, _, _, _, count] = entry.instructions() else { unreachable!() };
        let [sum, divisor] = *division.inputs() else { unreachable!() };
        let counter = count.inputs()[1];
        let outputs = Epilogue::new(&kernel, Some(sum), &[divisor, counter]).unwrap();
        assert_eq!(outputs.output, Some(entry.input_ids()[1]));
        assert_eq!(outputs.divisor, Some(0));
        assert_eq!(outputs.statistics, [(entry.input_ids()[2], 0), (entry.input_ids()[3], 1)]);

        // A result needed outside the schedule cannot be silently dropped.
        assert!(Epilogue::new(&kernel, Some(sum), &[divisor]).is_none());
    }

    #[test]
    fn test_epilogue_new_normalized_rows() {
        /// Stores the divisor separately before using it to normalize the other row value.
        #[kernel(crate = "ryft_kernels")]
        fn normalize(
            #[output(data_type = F32, shape = [1, 128])] scales: &mut Array,
            #[output(data_type = F32, shape = [1, 128])] normalized: &mut Array,
        ) {
            let mut total = zeros::<f32>([128, 1]);
            let mut scale = zeros::<f32>([128, 1]);
            for _index in 0..2 {
                total += 1.0;
                scale += 2.0;
            }

            scales.store(scale.reshape([1, 128]));
            normalized.store((total / scale).reshape([1, 128]));
        }

        let definition = normalize::definition().unwrap();
        let kernel = definition.verify().unwrap();
        let entry = definition.body().entry_region();
        let [.., division, _, _] = entry.instructions() else { unreachable!() };
        let [total, scale] = *division.inputs() else { unreachable!() };
        let outputs = Epilogue::new(&kernel, None, &[total, scale]).unwrap();
        assert_eq!(outputs.quotients, [[0, 1]]);
        assert_eq!(outputs.statistics, [(entry.input_ids()[0], 1), (entry.input_ids()[1], 2)]);
        assert!(Epilogue::new(&kernel, None, &[scale]).is_none());
    }

    #[test]
    fn test_epilogue_new_reshape() {
        /// A reshape can change row boundaries only when consecutive output rows have no gaps.
        #[kernel(crate = "ryft_kernels", grid(tile = TILES))]
        fn reshape<const TILES: usize>(
            #[output(data_type = F32, shape = [64, TILES * 64], block = [64, 64], index = [0, tile])]
            output: &mut Array,
        ) {
            let mut total = zeros::<f32>([128, 32]);
            for _index in 0..2 {
                total += 1.0;
            }
            output.store(total.reshape([64, 64]));
        }

        let check = |definition: KernelDefinition| {
            let kernel = definition.verify().unwrap();
            let entry = definition.body().entry_region();
            let [.., reshape, _] = entry.instructions() else { unreachable!() };
            Epilogue::new(&kernel, Some(reshape.inputs()[0]), &[])
        };
        let output = check(reshape::definition::<1>().unwrap()).unwrap();
        assert_eq!(output.reshaped_width, Some(32));
        assert!(check(reshape::definition::<2>().unwrap()).is_none());
    }

    #[test]
    fn test_complete_parameter() {
        /// Each program reads one column group using the full input row stride.
        #[kernel(crate = "ryft_kernels", grid(tile = 2))]
        fn copy(
            #[input(data_type = F32, rank = 2, block = [128, 32], index = [0, tile], boundary = masked)] input: &Array,
            #[output(data_type = F32, shape = [128, 64], block = [128, 32], index = [0, tile])] output: &mut Array,
        ) {
            output.store(input.load_or(0.0));
        }

        // Short rows require padding. An odd row stride leaves the second row misaligned.
        for (width, accepted) in [(64, true), (60, false), (65, false)] {
            let definition = copy::definition(&ArrayType::new_static(DataType::F32, [128, width])).unwrap();
            let kernel = definition.verify().unwrap();
            let input = definition.body().input_ids()[0];
            assert_eq!(complete_parameter(&kernel, input, KernelParameterAccess::ReadOnly).is_some(), accepted);
        }
    }
}
