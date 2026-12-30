//! Supplies the initial values of a product loop and the stores after it, for loops whose computation threads own
//! complete rows or half rows.
//!
//! These loops keep their matrices in tensor memory and their row values in registers, so the ordinary arrays before
//! and after the loop never exist. An [`Initializer`] replaces the entry instructions that compute a value before the
//! first iteration. An [`Epilogue`] replaces all entry instructions after the last loop.
//!
//! ```text
//! ┌───────────────┬────────────────────────┬────────────────────────┬───────────────────────┐
//! │               │ before the first loop  │ in every iteration     │ after the last loop   │
//! ├───────────────┼────────────────────────┼────────────────────────┼───────────────────────┤
//! │ global memory │ parameters read by     │ tiles read by the copy │ outputs written by    │
//! │               │ `Initializer`          │ warp, stored tiles     │ `Epilogue`            │
//! ├───────────────┼────────────────────────┼────────────────────────┼───────────────────────┤
//! │ tensor memory │ rows of the invariant  │ invariant input, sum   │ sum, read at most 64  │
//! │               │ input and initial sum  │ and two slots          │ columns at a time     │
//! ├───────────────┼────────────────────────┼────────────────────────┼───────────────────────┤
//! │ registers     │ initial row values     │ row values carried by  │ row values, quotients │
//! │               │                        │ each thread            │ and final counter     │
//! └───────────────┴────────────────────────┴────────────────────────┴───────────────────────┘
//! ```
//!
//! The diagram describes the [product pipeline](crate::kernels::gpu::lowering::products). The two-block schedules in
//! [`dual`](crate::kernels::gpu::lowering::dual) use the same types for their sums and row inputs, and the ordinary
//! placement uses them for a block-scaled sum that stays in tensor memory. In every case, planning builds both types.
//! Emission then calls [`Lowering::initialize_matrix`] for matrices and [`Lowering::initialize_row`] for row values
//! before the loop, and [`Lowering::store_outputs`] after it. The split-product schedule instead uses
//! [`Lowering::initialize_split_product_row`] for row values and [`Lowering::store_split_product_output`] after the
//! loop.
//!
//! # Complete Windows
//!
//! Generated code accesses the parameters without masking individual elements. This is valid only for complete windows,
//! which means that the parameter's mapping selects a whole tile inside the array at every grid point. A matrix also
//! needs a row stride that is a multiple of 16 bytes, because every vector access requires 16-byte alignment.
//!
//! A matrix store retains the parameter's row stride. If the kernel reshapes the matrix before the store, consecutive
//! rows of the matrix no longer start one parameter row apart. Such a store can cross row boundaries of the parameter,
//! so it requires the entire output tile to occupy one aligned, contiguous interval. Each row then starts at a multiple
//! of the original matrix width.

use std::borrow::Cow;
use std::collections::HashSet;
use std::ops::Range;

use ryft_core::{
    ArrayIrOperation, ArrayIrValue, ArrayMemberType, ArrayOperation, AtomId, DataType, DivOperation, InstructionId,
    Typed, ValueId,
};
use ryft_kernels::{KernelExtension, KernelOperation, KernelParameter, KernelParameterAccess, VerifiedKernel};
use ryft_mlir::dialects::arith::IntegerComparisonPredicate;
use ryft_mlir::dialects::builtin::VectorTypeDimension;
use ryft_mlir::dialects::{arith, llvm, vector};
use ryft_mlir::{DetachedBlock, Type, Value};

use crate::kernels::gpu::Error;
use crate::kernels::gpu::lowering::arrays::{element_bits, one_bits, splat};
use crate::kernels::gpu::lowering::memory::contiguous_tile_bytes;
use crate::kernels::gpu::lowering::pipeline::{array_literal, capture_starts};
use crate::kernels::gpu::lowering::rows::tile_elements;
use crate::kernels::gpu::lowering::{KernelValue, Lowered, Lowering, Reference, append};

/// The value of one array before the first loop. The array is either a matrix whose rows go to tensor memory or an
/// array with one scalar per row, which each computation thread keeps in a register.
///
/// Planning builds an initializer for each such value that enters a loop. Emission reads it to load or generate the
/// value, one row per computation thread. The entry region still computes any scalar that a broadcast repeats, so that
/// happens only once.
pub(super) struct Initializer {
    /// Indices of the entry instructions that this initializer replaces. The list is empty for a constant atom,
    /// which has no instruction.
    instructions: Vec<usize>,

    /// Value to read or repeat for each row.
    source: Source,

    /// Element type before packing the row into tensor memory columns.
    data_type: DataType,

    /// Number of elements per row, or one for a row scalar. This can be less than the width of the source after
    /// [`Self::keep_prefix`] or [`Self::partition_sum`].
    width: usize,
}

impl Initializer {
    /// Recognizes an initial value with 128 rows. See [`Self::for_rows`] for the supported sources.
    pub(super) fn new<Extension: KernelExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        atom: AtomId,
    ) -> Option<Self> {
        Self::for_rows(kernel, atom, 128)
    }

    /// Recognizes the entry value `atom` as an initial value, or returns `None` so that the caller declines the
    /// schedule that needs it.
    ///
    /// The value must have shape `[rows]`, `[rows, 1]` or `[rows, width]`, where `width` is a positive multiple of 32.
    /// A matrix with more than one column must hold `F32`, `F16` or `BF16` elements. The value must come from one of
    /// the following sources, and no loop may precede the instruction that produces it:
    ///
    ///   - A constant, fill, zero or one with the same bits in every element.
    ///   - A broadcast of a rank-0 array.
    ///   - A read of a complete window of a read-only parameter. A row scalar can also come from a reshape of such
    ///     a read, because the reshape keeps the flat order of the elements.
    ///   - A matrix that rearranges one tile of a read-only parameter, as described on [`TileSource`].
    pub(super) fn for_rows<Extension: KernelExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        atom: AtomId,
        rows: usize,
    ) -> Option<Self> {
        let entry = kernel.definition().body().entry_region_ref();
        let value = &entry.atoms()[atom.index()];
        let r#type = value.r#type();
        let array = r#type.as_array_type().ok()?;
        let data_type = array.data_type();
        let width = match array.static_shape()?.dimensions() {
            [height] | [height, 1] if *height == rows => 1,
            [height, width] if *height == rows && *width != 0 && width.is_multiple_of(32) => *width,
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

    /// Returns the entry reference to the read-only parameter whose complete window supplies this value. Returns `None`
    /// for a uniform value and for a [`TileSource`], whose elements do not follow the order of the window.
    pub(super) fn parameter(&self) -> Option<AtomId> {
        match self.source {
            Source::Parameter(input) => Some(input),
            Source::Literal(_) | Source::Scalar(_) | Source::Tile(_) => None,
        }
    }

    /// Returns whether every element is known during planning to have the all-zero bit pattern. This excludes negative
    /// floating-point zero.
    pub(super) fn is_zero(&self) -> bool {
        matches!(self.source, Source::Literal(0))
    }

    /// Returns the indices of the entry instructions that this initializer replaces. The caller must not emit them.
    pub(super) fn instructions(&self) -> impl Iterator<Item = usize> {
        self.instructions.iter().copied()
    }

    /// Narrows a matrix to its first `width` elements per row, which is the part that the block can hold in tensor
    /// memory. The caller supplies the remaining columns from shared memory. Returns `None` without changing the
    /// initializer unless the matrix is a complete parameter window and `width` is a positive multiple of 32 below the
    /// current width.
    pub(super) fn keep_prefix(&mut self, width: usize) -> Option<()> {
        self.parameter()?;
        if width == 0 || width >= self.width || !width.is_multiple_of(32) {
            return None;
        }
        self.width = width;
        Some(())
    }

    /// Narrows an initial sum to the `channels` output columns that one block owns. Returns `None` unless the sum
    /// starts at a literal zero, which can seed any columns without adjusting an input window.
    pub(super) fn partition_sum(&mut self, channels: usize) -> Option<()> {
        if !self.is_zero() {
            return None;
        }
        self.width = channels;
        Some(())
    }
}

/// Where an [`Initializer`] gets the elements of a row. The first two sources give all rows the same value, and the
/// last two let each row read its own elements from global memory.
enum Source {
    /// Bit pattern of one element repeated across the entire array.
    Literal(u64),

    /// Entry atom holding a scalar to broadcast across all rows.
    Scalar(AtomId),

    /// Entry reference to a read-only parameter whose window contains every row.
    Parameter(AtomId),

    /// Rows of a tile at a position computed before the first loop. Only a matrix can have this source.
    Tile(TileSource),
}

/// An `F16` or `BF16` matrix that rearranges one contiguous tile of a read-only parameter. The position of the tile can
/// depend on runtime values. The kernel loads the tile and then changes its shape, for example because the parameter
/// stores the matrix in cells that keep a few consecutive columns together.
///
/// Each computation thread reads its row in groups of eight consecutive elements, which keeps every access aligned to
/// 16 bytes. Column `c` of row `t` is the element `t * row_stride + groups[c / 8] + c % 8` of the tile.
struct TileSource {
    /// Entry reference to the parameter.
    reference: AtomId,

    /// Entry atoms holding the first element of the tile along each axis.
    starts: Vec<AtomId>,

    /// Extents of the tile, one per parameter axis.
    block: Vec<usize>,

    /// Bit pattern of every element of a tile outside of the parameter.
    padding: u64,

    /// Distance in elements between the rows of consecutive computation threads. This is a multiple of eight.
    row_stride: usize,

    /// Position in the tile of each group of eight columns of the first row, in elements. Each is a multiple of eight.
    groups: Vec<usize>,
}

impl TileSource {
    /// Recognizes a chain of reshapes and transposes after a tile load. Returns the tile and the indices of the entry
    /// instructions that it replaces, from the last shape change back to the load.
    ///
    /// Returns `None` unless all of the following hold, where `atom` is the final matrix and `width` its number of
    /// columns:
    ///
    ///   - The parameter holds `F16` or `BF16` elements in a complete window, and its last extent is a multiple of
    ///     eight.
    ///   - The load has no reference transforms, needs no runtime assertion and pads with a constant.
    ///   - Along each axis, the tile either has extent one or covers the whole window. After the leading axes of extent
    ///     one, it covers the whole parameter, so its elements are contiguous.
    ///   - The shape changes give every row the regular layout described on [`TileSource`].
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
        let row_stride = elements[width].checked_sub(elements[0])?;
        let groups = elements[..width].iter().copied().step_by(8).collect::<Vec<_>>();
        let aligned = row_stride.is_multiple_of(8) && groups.iter().all(|group| group.is_multiple_of(8));
        let matches = elements.iter().enumerate().all(|(index, &element)| {
            let (thread, column) = (index / width, index % width);
            element == thread * row_stride + groups[column / 8] + column % 8
        });

        (aligned && matches).then(|| {
            let source = Self {
                reference,
                starts: starts.to_vec(),
                block: block.to_vec(),
                padding: element_bits(padding.storage_bytes()),
                row_stride,
                groups,
            };
            (source, chain)
        })
    }
}

/// The stores that follow a loop. They write an optional matrix, which is the final sum of the loop, from tensor memory
/// and any number of row values or the final counter from registers.
///
/// Planning builds an epilogue from the entry instructions after the loop. Emission passes it to
/// [`Lowering::store_outputs`] or [`Lowering::store_split_product_output`]. The matrix goes through the following
/// steps, and each step before the store is optional.
///
/// ```text
/// `F32` sum ──▶ divide each row ──▶ multiply by a scalar ──▶ convert to `F16` or `BF16` ──▶ store
/// ```
///
/// *Statistics* are the additional stores of row values, their quotients and the counter. Fields that refer to them use
/// positions in the *final row state*, which is the list of row values that the caller passes to [`Self::new`]. The
/// quotients extend that list.
pub(super) struct Epilogue {
    /// Indices of the entry instructions that these final stores replace.
    instructions: Range<usize>,

    /// Entry reference to the parameter that receives the matrix, unless the loops only store tiles.
    output: Option<AtomId>,

    /// Number of columns of the matrix before a reshape, if the kernel reshapes it before the store. The output tile is
    /// then one contiguous interval, and this width replaces the parameter's row stride.
    reshaped_width: Option<usize>,

    /// Position in the final row state of the value that divides each row of the matrix, if any.
    divisor: Option<usize>,

    /// Exact `F32` bits of a scalar factor applied after any division and before conversion.
    multiplier: Option<u64>,

    /// Numerator and denominator positions for each row division, in order. The quotients follow the final
    /// loop state so that a store can still read either input.
    quotients: Vec<[usize; 2]>,

    /// Destination reference and position in the final row state or its quotients for each additional store.
    statistics: Vec<(AtomId, usize)>,
}

impl Epilogue {
    /// Matches all entry instructions after the last loop. Returns `None` if any of them does something other than the
    /// steps described on [`Epilogue`], so that the caller declines the schedule that needs it.
    ///
    /// The matrix can be stored directly or after a row normalization, a scalar multiplication and a narrowing
    /// conversion in that order. The kernel can reshape a contiguous matrix or row value before its store, because the
    /// reshape preserves the flat index of each element. Each store must name a distinct write-only parameter with a
    /// complete window.
    ///
    /// # Parameters
    ///
    ///   - `kernel`: Kernel whose entry region contains the loops.
    ///   - `sum`: Matrix output of the last loop, or `None` if the loops have no sum. The epilogue must store a given
    ///     sum.
    ///   - `rows`: Final row values and the final counter, in the order in which emission passes them to
    ///     [`Lowering::store_outputs`].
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
        Self::from_range(kernel, last + 1..instructions.len(), sum, rows)
    }

    /// Matches the two independent stores of a two-block loop. Each `F32` sum can be stored directly, scaled by
    /// a constant or converted to half precision after optional scaling. Preserving `F32` lets the caller add
    /// partial sums from several programs before rounding. The stores may appear in either order. The result
    /// follows `sums` so each epilogue stays paired with its tensor memory columns.
    ///
    /// Returns `None` if `id` is not the first loop of the entry region, if both stores use the same parameter or any
    /// other instruction follows the loop.
    pub(super) fn pair<Extension: KernelExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        id: InstructionId,
        sums: [AtomId; 2],
    ) -> Option<[Self; 2]> {
        let entry = kernel.definition().body().entry_region_ref();
        let instructions = entry.instructions();
        let loop_index = instructions.iter().position(|instruction| {
            matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::While(_)))
        })?;
        if id != InstructionId::new(entry.id(), loop_index) {
            return None;
        }

        let mut outputs = [None, None];
        let mut start = loop_index + 1;
        for _ in 0..2 {
            let first = instructions.get(start)?;
            let store = matches!(first.operation(), KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(_)));

            // A store takes its destination before the value. Arithmetic takes the sum first.
            let sum = if store { *first.inputs().get(1)? } else { *first.inputs().first()? };
            let position = sums.iter().position(|&value| value == sum)?;
            if !instructions[loop_index].outputs().contains(&sum)
                || entry.atoms()[sum.index()].r#type().as_array_type().ok()?.data_type() != DataType::F32
            {
                return None;
            }

            let scaled =
                matches!(first.operation(), KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Mul(_))));
            let conversion = start + usize::from(scaled);
            let converted = matches!(
                instructions.get(conversion)?.operation(),
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::ConvertElementType(_)))
            );
            let end = conversion + usize::from(converted) + 1;
            if end > instructions.len() {
                return None;
            }
            outputs[position] = Some(Self::from_range(kernel, start..end, Some(sum), &[])?);
            start = end;
        }

        let [first, second] = outputs;
        let outputs = [first?, second?];
        (start == instructions.len() && outputs[0].output != outputs[1].output).then_some(outputs)
    }

    /// Returns the indices of the entry instructions that the final stores replace. The caller must not emit them.
    pub(super) fn instructions(&self) -> impl Iterator<Item = usize> {
        self.instructions.clone()
    }

    /// Matches the entry instructions in the range `instructions`, which must contain all consumers of the matrix `sum`
    /// and the row values `rows`. [`Self::new`] describes the accepted forms.
    fn from_range<Extension: KernelExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        instructions: Range<usize>,
        sum: Option<AtomId>,
        rows: &[AtomId],
    ) -> Option<Self> {
        let entry = kernel.definition().body().entry_region_ref();
        let mut positions = vec![None; entry.atoms().len()];
        for (position, row) in rows.iter().enumerate() {
            positions[row.index()] = Some(position);
        }

        let mut value = sum;
        let mut divisor = None;
        let mut multiplier = None;
        let mut converted = false;
        let mut reshaped_width = None;
        let mut output = None;
        let mut quotients = Vec::new();
        let mut statistics = Vec::new();
        let mut destinations = HashSet::new();
        for instruction in &entry.instructions()[instructions.clone()] {
            let KernelOperation::Portable(operation) = instruction.operation() else { return None };
            let inputs = instruction.inputs();
            let matrix = output.is_none() && value.is_some() && inputs.first().copied() == value;
            let arithmetic = matrix && !converted && multiplier.is_none() && reshaped_width.is_none();
            match operation {
                ArrayIrOperation::Array(ArrayOperation::Div(_)) if arithmetic && divisor.is_none() => {
                    let factor = entry.atoms()[inputs[1].index()].r#type();
                    if !matches!(factor.as_array_type().ok()?.static_shape()?.dimensions(), [128 | 256, 1]) {
                        return None;
                    }
                    divisor = Some(positions[inputs[1].index()]?);
                    value = Some(instruction.outputs()[0]);
                }
                ArrayIrOperation::Array(ArrayOperation::Mul(_)) if arithmetic => {
                    let factor = array_literal(kernel.definition(), ValueId::new(entry.id(), inputs[1]))?;
                    if factor.r#type().rank() != 0 || factor.r#type().data_type() != DataType::F32 {
                        return None;
                    }
                    multiplier = Some(splat(factor)?);
                    value = Some(instruction.outputs()[0]);
                }
                ArrayIrOperation::Array(ArrayOperation::Div(_)) if !matrix => {
                    // Broadcasting different row shapes can produce a matrix instead of one quotient per row.
                    let numerator = entry.atoms()[inputs[0].index()].r#type();
                    let array = numerator.as_array_type().ok()?;
                    if numerator != entry.atoms()[inputs[1].index()].r#type()
                        || array.data_type() != DataType::F32
                        || !matches!(array.static_shape()?.dimensions(), [128 | 256] | [128 | 256, 1])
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

        Some(Self { instructions, output, reshaped_width, divisor, multiplier, quotients, statistics })
    }
}

impl<'c, 't> Lowering<'c, 't> {
    /// Writes the calling computation thread's row of an initial matrix to tensor memory. Each store writes a
    /// power-of-two number of at most 64 packed columns. The stores are asynchronous, so the caller waits once for all
    /// initial stores.
    ///
    /// # Parameters
    ///
    ///   - `block`: Block that only the computation threads run.
    ///   - `lane`: Tensor memory address of the calling warp's first row. Each of its threads stores to its own row.
    ///   - `first_column`: First column of the matrix relative to `lane`.
    ///   - `initial`: Matrix to write.
    ///   - `values`: Entry values indexed by atom.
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

    /// Copies the calling computation thread's row of a tile to tensor memory, or writes the padding if the tile lies
    /// outside of the parameter. The parameters have the same meaning as in [`Self::initialize_matrix`]. `data_type`
    /// has 16 bits, so each group of eight elements fills four columns.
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
            let inside =
                append(block, arith::cmpi(start, extent, IntegerComparisonPredicate::UnsignedLessThan, location)?)?;
            valid = append(block, arith::andi(valid, inside, location)?)?;
            let stride = self.index(block, window.strides[axis])?;
            offset = self.row_major_index(block, start, stride, offset)?;
        }

        // Redirect a tile outside of the parameter to its first element, which is always readable.
        let zero = self.index(block, 0)?;
        let row_stride = self.index(block, tile.row_stride)?;
        let first = self.row_major_index(block, self.thread, row_stride, offset)?;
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

    /// Returns the calling computation thread's scalar of an initial row value. The thread index selects the row. The
    /// caller emits this read before the loop, so the value is also available when the first loop has no iterations.
    pub(super) fn initialize_row(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        initial: &Initializer,
        values: &[Option<Lowered<'c, 't>>],
    ) -> Result<KernelValue<'c, 't>, Error> {
        self.row_value(block, initial, None, values)
    }

    /// Returns the calling thread's scalar of an initial row value in the split-product schedule, where the block with
    /// cluster rank `rank` owns half the rows. All threads that share a row read the same scalar.
    pub(super) fn initialize_split_product_row(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        initial: &Initializer,
        rank: KernelValue<'c, 't>,
        values: &[Option<Lowered<'c, 't>>],
    ) -> Result<KernelValue<'c, 't>, Error> {
        self.row_value(block, initial, Some(rank), values)
    }

    /// Returns the scalar of the row that the calling thread owns. Only a value from a parameter depends on the row. A
    /// `rank` selects the row distribution of the split-product schedule, and `None` gives thread `t` row `t`.
    fn row_value(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        initial: &Initializer,
        rank: Option<KernelValue<'c, 't>>,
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
                let row = match rank {
                    Some(rank) => self.split_product_row(block, rank, window.shape.iter().product::<usize>() / 2)?,
                    None => self.thread,
                };
                let (index, _) = self.address(block, window, row)?;
                self.load(block, &window.buffer, index)
            }
            Source::Tile(_) => unreachable!("a tile always supplies a complete matrix"),
        }
    }

    /// Returns the logical row of the calling thread in the split-product schedule. Each block owns `rows`
    /// consecutive rows, which successive groups of `rows` threads repeat at different column offsets.
    fn split_product_row(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        rank: KernelValue<'c, 't>,
        rows: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let rank = append(block, arith::index_castui(rank, self.mlir_context.index_type(), self.location)?)?;
        let rows = self.index(block, rows)?;
        let local = append(block, arith::remui(self.thread, rows, self.location)?)?;
        self.row_major_index(block, rank, rows, local)
    }

    /// Emits all stores of an [`Epilogue`]. Each computation thread streams its row of the matrix from tensor memory to
    /// the output parameter and then stores its own row values. Division precedes rounding, including on rows whose
    /// normalizer is zero. Only thread zero writes an output with a single element, such as the counter, because all
    /// rows share it.
    ///
    /// The caller must have waited for the last update of the sum.
    ///
    /// # Parameters
    ///
    ///   - `block`: Block that only the computation threads run.
    ///   - `lane`: Tensor memory address of the calling warp's first row at the first column of the sum.
    ///   - `local_channels`: Number of output columns that this block owns if a sum can span several blocks. Each block
    ///     then writes its own columns, and only the block with the first columns stores the row values. `None` stores
    ///     the complete matrix.
    ///   - `outputs`: Stores to emit.
    ///   - `rows`: Final row state in the order that [`Epilogue::new`] received.
    ///   - `values`: Entry values indexed by atom.
    pub(super) fn store_outputs(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        lane: KernelValue<'c, 't>,
        local_channels: Option<usize>,
        outputs: &Epilogue,
        rows: &[KernelValue<'c, 't>],
        values: &[Option<Lowered<'c, 't>>],
    ) -> Result<(), Error> {
        let first_channel = local_channels.and(self.first_channel);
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
            let start = match first_channel {
                Some(first) => append(block, arith::addi(start, first, self.location)?)?,
                None => start,
            };

            self.store_output_row(block, lane, window, start, local_channels.unwrap_or(channels), outputs, &rows)?;
        }

        if outputs.statistics.is_empty() {
            return Ok(());
        }

        // Every block that shares the sum computes identical row values. Only the block that owns the first output
        // columns may store them.
        let statistics = |body: &mut DetachedBlock<'c, 't>| {
            for &(destination, position) in &outputs.statistics {
                let window = values[destination.index()].as_ref().unwrap().reference();
                if window.shape.iter().all(|&extent| extent == 1) {
                    let zero = self.index(body, 0)?;
                    let first = append(
                        body,
                        arith::cmpi(self.thread, zero, IntegerComparisonPredicate::Equal, self.location)?,
                    )?;
                    self.when(body, first, |body| self.store(body, &window.buffer, window.offset, rows[position]))?;
                } else {
                    let (index, _) = self.address(body, window, self.thread)?;
                    self.store(body, &window.buffer, index, rows[position])?;
                }
            }
            Ok(())
        };

        if let Some(first) = first_channel {
            let zero = self.index(block, 0)?;
            let leader = append(block, arith::cmpi(first, zero, IntegerComparisonPredicate::Equal, self.location)?)?;
            self.when(block, leader, statistics)
        } else {
            statistics(block)
        }
    }

    /// Emits the matrix store of an [`Epilogue`] in the split-product schedule. For 256 logical rows each block owns
    /// 128 complete rows. Warps 0 to 3 store the first 64 columns and warps 4 to 7 store the remaining 64 columns.
    ///
    /// For 128 logical rows, tensor memory holds each row in two physical rows. Rows 0 to 63 hold the first half of the
    /// output columns and physical rows 64 to 127 hold the second half. Warps 4 to 7 access the same physical rows as
    /// warps 0 to 3, so they read the remaining tensor memory columns of each row. With `C` for a quarter of the output
    /// columns of the cluster, the distribution is as follows. The output columns are relative to `first_channel`.
    ///
    ///   | Threads    | Physical Rows | Tensor Memory Columns | Output Columns |
    ///   | ---------- | ------------- | --------------------- | -------------- |
    ///   | 0 to 63    | 0 to 63       | `0..C`                | `0..C`         |
    ///   | 64 to 127  | 64 to 127     | `0..C`                | `2C..3C`       |
    ///   | 128 to 191 | 0 to 63       | `C..2C`               | `C..2C`        |
    ///   | 192 to 255 | 64 to 127     | `C..2C`               | `3C..4C`       |
    ///
    /// # Parameters
    ///
    ///   - `block`: Block that only the eight pointwise warps run.
    ///   - `lane`: Tensor memory address of the calling warp's first physical row at the first column of the sum.
    ///   - `rank`: Rank of the block in its cluster.
    ///   - `first_channel`: First output column that the cluster owns. A cluster owns at most 256 columns.
    ///   - `epilogue`: Stores to emit. It must have a matrix and no row values.
    ///   - `values`: Entry values indexed by atom.
    pub(super) fn store_split_product_output(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        lane: KernelValue<'c, 't>,
        rank: KernelValue<'c, 't>,
        first_channel: KernelValue<'c, 't>,
        epilogue: &Epilogue,
        values: &[Option<Lowered<'c, 't>>],
    ) -> Result<(), Error> {
        let window = values[epilogue.output.unwrap().index()].as_ref().unwrap().reference();
        debug_assert!(matches!(window.shape.as_slice(), [128, 128 | 256 | 512] | [256, 128]));

        let rows = window.shape[0] / 2;
        let columns = if rows == 128 { 64 } else { window.shape[1].min(256) / 4 };
        let row = self.split_product_row(block, rank, rows)?;
        let threads = self.index(block, 128)?;
        let group = append(block, arith::divui(self.thread, threads, self.location)?)?;
        let step = self.index(block, columns)?;
        let offset = append(block, arith::muli(group, step, self.location)?)?;
        let mut column = append(block, arith::addi(first_channel, offset, self.location)?)?;
        if rows == 64 {
            let rows = self.index(block, rows)?;
            let pair = append(block, arith::divui(self.thread, rows, self.location)?)?;
            let two = self.index(block, 2)?;
            let half = append(block, arith::remui(pair, two, self.location)?)?;
            let width = self.index(block, 2 * columns)?;
            column = self.row_major_index(block, half, width, column)?;
        }

        let stride = self.index(block, window.strides[0])?;
        let start = self.row_major_index(block, row, stride, window.offset)?;
        let start = append(block, arith::addi(start, column, self.location)?)?;
        let offset =
            append(block, arith::index_castui(offset, self.mlir_context.signless_integer_type(32), self.location)?)?;
        let lane = append(block, arith::addi(lane, offset, self.location)?)?;
        self.store_output_row(block, lane, window, start, columns, epilogue, &[])
    }

    /// Streams `channels` adjacent columns of the calling thread's row from tensor memory to global memory. It applies
    /// the divisor, the multiplier and the conversion of `epilogue` on the way. Each step stores up to 32 packed words
    /// to limit register pressure when a split product writes both running sums in `F32`.
    ///
    /// # Parameters
    ///
    ///   - `block`: Block that only the threads owning rows run.
    ///   - `lane`: Tensor memory address of the calling warp's first row at the first column to read.
    ///   - `window`: Window of the output parameter.
    ///   - `start`: Flat index of the first element to write in the parameter's array.
    ///   - `channels`: Number of columns to store.
    ///   - `epilogue`: Source of the divisor and the multiplier.
    ///   - `rows`: Final row state, which holds the divisor.
    #[allow(clippy::too_many_arguments)]
    fn store_output_row(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        lane: KernelValue<'c, 't>,
        window: &Reference<'c, 't>,
        start: KernelValue<'c, 't>,
        channels: usize,
        epilogue: &Epilogue,
        rows: &[KernelValue<'c, 't>],
    ) -> Result<(), Error> {
        let data_type = window.buffer.r#type.data_type();
        let elements = 32 / data_type.bit_width();
        let width = channels.min(32 * elements);
        let columns = width / elements;
        let divisor = epilogue.divisor.map(|index| self.broadcast_vector(block, rows[index], width)).transpose()?;
        let multiplier = epilogue
            .multiplier
            .map(|bits| {
                let value = self.literal(block, DataType::F32, bits)?;
                self.broadcast_vector(block, value, width)
            })
            .transpose()?;

        for column in (0..channels).step_by(width) {
            let mut row = self.tmem_load_vector(block, lane, column, width)?;
            if let Some(divisor) = divisor {
                row = append(block, arith::divf(row, divisor, self.location)?)?;
            }
            if let Some(multiplier) = multiplier {
                row = append(block, arith::mulf(row, multiplier, self.location)?)?;
            }
            let packed = self.tmem_pack_vector(block, row, data_type, columns)?;
            let offset = self.index(block, column)?;
            let index = append(block, arith::addi(start, offset, self.location)?)?;
            self.store_global_vector(block, window, index, packed)?;
        }
        Ok(())
    }

    /// Returns a vector that repeats the scalar `source` across `width` columns.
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

/// Returns the parameter behind the entry input `reference` if generated code can access its window without masking.
/// The parameter must have the given access and a complete window at every grid point.
///
/// For a matrix with 128 or 256 rows, the row stride of the array must be a multiple of 16 bytes, which preserves the
/// 16-byte alignment of every vector access. The tile width and the vector length are already multiples of 16 bytes.
fn complete_parameter<'a, Extension: KernelExtension>(
    kernel: &'a VerifiedKernel<'_, Extension>,
    reference: AtomId,
    access: KernelParameterAccess,
) -> Option<&'a KernelParameter> {
    let parameter = parameter_window(kernel, reference, access)?;
    let array = parameter.r#type();
    if let [128 | 256, width] = parameter.mapping().block_shape()
        && *width > 1
        && !(array.static_shape()?.dimensions()[1] * array.data_type().bit_width()).is_multiple_of(128)
    {
        return None;
    }

    Some(parameter)
}

/// Returns the parameter behind the entry input `reference` with the given access if its mapping selects a complete
/// tile inside the array at every grid point. Unlike [`complete_parameter`], this function does not check the alignment
/// of the rows.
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

    use crate::kernels::gpu::lowering::tests::loop_id;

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
            #[output(data_type = BF16, shape = [256, 32])] output: &mut Array,
            #[output(data_type = F32, shape = [1, 256])] scales: &mut Array,
            #[output(data_type = U32, shape = [])] count: &mut Array,
        ) {
            let end = limit.load();
            let mut total = zeros::<f32>([256, 32]);
            let mut scale = full::<f32>([256, 1], 1.0);
            let mut index = 0u32;
            #[bound(2)]
            while index < end {
                total += 1.0;
                scale += 1.0;
                index += 1u32;
            }

            output.store(((total / scale) * 0.25) as bf16);
            scales.store(scale.reshape([1, 256]));
            count.store(index);
        }

        let definition = normalize::definition(&ArrayType::scalar(DataType::U32)).unwrap();
        let kernel = definition.verify().unwrap();
        let entry = definition.body().entry_region();
        let [.., division, _, _, _, _, _, count] = entry.instructions() else { unreachable!() };
        let [sum, divisor] = *division.inputs() else { unreachable!() };
        let counter = count.inputs()[1];
        let outputs = Epilogue::new(&kernel, Some(sum), &[divisor, counter]).unwrap();
        assert_eq!(outputs.output, Some(entry.input_ids()[1]));
        assert_eq!(outputs.divisor, Some(0));
        assert_eq!(outputs.multiplier, Some(u64::from(0.25f32.to_bits())));
        assert_eq!(outputs.statistics, [(entry.input_ids()[2], 0), (entry.input_ids()[3], 1)]);

        // A result needed outside the schedule cannot be silently dropped.
        assert!(Epilogue::new(&kernel, Some(sum), &[divisor]).is_none());
    }

    #[test]
    fn test_epilogue_new_normalized_rows() {
        /// Stores the divisor separately before using it to normalize the other row value.
        #[kernel(crate = "ryft_kernels")]
        fn normalize(
            #[output(data_type = F32, shape = [1, 256])] scales: &mut Array,
            #[output(data_type = F32, shape = [1, 256])] normalized: &mut Array,
        ) {
            let mut total = zeros::<f32>([256, 1]);
            let mut scale = zeros::<f32>([256, 1]);
            for _index in 0..2 {
                total += 1.0;
                scale += 2.0;
            }

            scales.store(scale.reshape([1, 256]));
            normalized.store((total / scale).reshape([1, 256]));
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
    fn test_epilogue_pair() {
        /// Reverse the stores so that a gain must follow its sum, even when both matrices have the same shape.
        #[kernel(crate = "ryft_kernels")]
        fn sums<const COUPLED: usize>(
            #[output(data_type = F32, shape = [128, 64])] first: &mut Array,
            #[output(data_type = BF16, shape = [128, 64])] second: &mut Array,
        ) {
            let mut left = zeros::<f32>([128, 64]);
            let mut right = zeros::<f32>([128, 64]);
            for _index in 0..2 {
                left += 1.0;
                right += 2.0;
            }

            second.store((right * 0.25) as bf16);
            #[specialize]
            let scaled = if COUPLED == 0 { left * 0.5 } else { left * right };
            first.store(scaled);
        }

        let pair = |definition: &KernelDefinition| {
            let kernel = definition.verify().unwrap();
            let entry = definition.body().entry_region();
            let id = loop_id(definition);
            let [.., right, _, _, left, _] = entry.instructions() else { unreachable!() };
            let sums = [left.inputs()[0], right.inputs()[0]];
            assert!(Epilogue::pair(&kernel, id, [sums[0]; 2]).is_none());
            Epilogue::pair(&kernel, id, sums)
        };

        let definition = sums::definition::<0>().unwrap();
        let entry = definition.body().entry_region();
        let [first, second] = pair(&definition).unwrap();
        assert_eq!(first.output, Some(entry.input_ids()[0]));
        assert_eq!(first.multiplier, Some(u64::from(0.5f32.to_bits())));
        assert_eq!(second.output, Some(entry.input_ids()[1]));
        assert_eq!(second.multiplier, Some(u64::from(0.25f32.to_bits())));
        assert!(pair(&sums::definition::<1>().unwrap()).is_none());
    }

    #[test]
    fn test_complete_parameter() {
        /// Each program reads one column group using the full input row stride.
        #[kernel(crate = "ryft_kernels", grid(tile = 2))]
        fn copy<const ROWS: usize>(
            #[input(data_type = F32, rank = 2, block = [ROWS, 32], index = [0, tile], boundary = masked)] input: &Array,
            #[output(data_type = F32, shape = [ROWS, 64], block = [ROWS, 32], index = [0, tile])] output: &mut Array,
        ) {
            output.store(input.load_or(0.0));
        }

        // Short rows require padding. An odd row stride leaves the second row misaligned.
        for (rows, width, accepted) in [(128, 64, true), (128, 60, false), (128, 65, false), (256, 65, false)] {
            let array = ArrayType::new_static(DataType::F32, [rows, width]);
            let definition = if rows == 128 { copy::definition::<128> } else { copy::definition::<256> };
            let definition = definition(&array).unwrap();
            let kernel = definition.verify().unwrap();
            let input = definition.body().input_ids()[0];
            assert_eq!(complete_parameter(&kernel, input, KernelParameterAccess::ReadOnly).is_some(), accepted);
        }
    }
}
