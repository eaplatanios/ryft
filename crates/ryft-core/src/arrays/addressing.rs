use std::fmt::Display;
use std::ops::Range;

use serde::{Deserialize, Serialize};

use ryft_macros::Parameter;

use crate::arrays::elements::{ArrayElement, validate_element_bytes};
use crate::arrays::macros::dispatch_on_array_element_type;
use crate::arrays::types::arrays::ArrayType;
use crate::arrays::types::data::DataType;
use crate::arrays::types::dimensions::Dimension;
use crate::arrays::types::layouts::{Layout, Tile, TileDimension, TiledLayout};
use crate::parameters::Parameter;
use crate::programs::{ProgramError, TypeError};

/// Checked mapping from a static [`ArrayType`]'s logical indices to its storage addresses. Addressing includes both
/// logical element offsets and physical byte ranges, and so it is broader than indexing alone. An array without an
/// explicit [`Layout`] uses dense row-major storage. [`Layout::Strided`] supports positive and negative byte strides,
/// deriving the base offset that keeps every addressed byte inside the allocation. [`Layout::Tiled`] follows
/// [XLA's tiled layout semantics](https://openxla.org/xla/tiled_layout), including minor-to-major ordering, nested
/// tiling, dimension combination, and tile padding semantics.
///
/// Construction validates the [`ArrayType`]'s static shape, layout structure, non-aliasing storage, and storage span.
/// It records whether the layout is dense row-major so that flat indexing can use the logical index directly.
#[derive(Clone, Debug)]
pub struct ArrayAddressing {
    /// Static [`ArrayType`] whose storage is addressed by this [`ArrayAddressing`].
    r#type: ArrayType,

    /// Whether the logical row-major order coincides with dense physical storage. This is just caching this information
    /// in order to improve performance for the most common case.
    dense_row_major: bool,
}

impl ArrayAddressing {
    /// Creates a new [`ArrayAddressing`] for the provided [`ArrayType`]. A [`Layout::Strided`] must keep the elements
    /// of the array apart, which is checked with a nesting rule. The axes with an extent larger than one are ordered by
    /// the magnitude of their byte strides, and each stride must be at least the byte span that the elements along all
    /// axes with smaller strides occupy (i.e., the element width plus, for each such axis, its stride times its extent
    /// minus one). Every layout that passes this rule addresses disjoint bytes for distinct elements, but the rule is
    /// conservative and rejects some layouts whose byte ranges are disjoint because the axes interleave rather than
    /// nest. For example, an `f32[3, 2]` with byte strides `[8, 12]` addresses its six elements at the disjoint offsets
    /// 0, 12, 8, 20, 16, and 28, while the stride 12 is smaller than the 20-byte span of the three elements along the
    /// axis with stride 8, so it is rejected. Such layouts are a limit of the strided extension rather than invalid
    /// storage, and the same elements can be stored with strides that nest (e.g., the row-major `[8, 4]` or the
    /// column-major `[4, 12]`).
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for a dynamically sized type, for a logical or physical size that cannot be
    /// represented, for a malformed tiled layout, and for a strided layout whose rank is not the rank of the type
    /// or that the nesting rule above rejects.
    pub fn new(r#type: ArrayType) -> Result<Self, ProgramError> {
        if r#type.shape().dimensions().iter().any(|dimension| matches!(dimension, Dimension::Dynamic(_))) {
            return Err(TypeError::invalid(format!(
                "cannot materialize a value of dynamically sized type `{}`; dynamically shaped values exist only in \
                 array programs over `ArrayIrOperation`",
                r#type,
            ))
            .into());
        }

        let mut addressing = Self { r#type, dense_row_major: false };
        let logical_byte_len = addressing.logical_byte_len_checked()?;

        // The descending permutation with no tiles already establishes the rank and validity of every axis.
        // Other layouts require structural validation even when there are no payload bytes.
        addressing.dense_row_major = match addressing.r#type.layout() {
            None => true,
            Some(Layout::Tiled(_)) if addressing.r#type.has_contiguous_row_major_layout() => true,
            Some(Layout::Tiled(layout)) => {
                let rank = addressing.r#type.rank();
                if layout.rank() != rank {
                    return Err(TypeError::invalid(format!(
                        "tiled layout rank {} does not match array rank {}",
                        layout.rank(),
                        rank,
                    ))
                    .into());
                }

                let mut seen = vec![false; rank];
                for axis in layout.minor_to_major() {
                    if *axis >= rank || seen[*axis] {
                        return Err(TypeError::invalid(format!(
                            "tiled layout minor-to-major dimensions must be a permutation of 0..{rank}",
                        ))
                        .into());
                    }
                    seen[*axis] = true;
                }

                let mut dimension_count = rank;
                for (tile_index, tile) in layout.tiles().iter().enumerate() {
                    if tile.dimensions().is_empty() || tile.dimensions().len() > dimension_count {
                        return Err(TypeError::invalid(format!(
                            "tile {} has {} dimensions but the tiled shape has {}",
                            tile_index,
                            tile.dimensions().len(),
                            dimension_count,
                        ))
                        .into());
                    }

                    let mut sized_count = 0usize;
                    for (position, dimension) in tile.dimensions().iter().enumerate() {
                        match dimension {
                            TileDimension::Sized(0) => {
                                return Err(TypeError::invalid(format!(
                                    "tile {tile_index} dimension {position} must have positive size",
                                ))
                                .into());
                            }
                            TileDimension::Sized(_) => sized_count += 1,
                            TileDimension::Combined if position + 1 == tile.dimensions().len() => {
                                return Err(TypeError::invalid(format!(
                                    "tile {tile_index} cannot combine its most minor dimension",
                                ))
                                .into());
                            }
                            TileDimension::Combined => {}
                        }
                    }
                    dimension_count = dimension_count - tile.dimensions().len() + 2 * sized_count;
                }

                logical_byte_len == 0
            }
            Some(Layout::Strided(layout)) => {
                let rank = addressing.r#type.rank();
                if layout.rank() != rank {
                    return Err(TypeError::invalid(format!(
                        "strided layout rank {} does not match array rank {}",
                        layout.rank(),
                        rank,
                    ))
                    .into());
                }

                // Exact row-major strides prove that elements cannot alias. For a non-empty payload, every stride
                // product fits in the checked logical byte length.
                let mut dense_stride = addressing.element_byte_width();
                let dense_row_major = logical_byte_len == 0
                    || layout.strides().iter().enumerate().rev().all(|(axis, &stride)| {
                        let matches = stride >= 0 && stride.unsigned_abs() == dense_stride;
                        dense_stride *= addressing.dimension(axis);
                        matches
                    });

                if !dense_row_major {
                    let mut axes = layout
                        .strides()
                        .iter()
                        .enumerate()
                        .filter(|(axis, _)| addressing.dimension(*axis) > 1)
                        .map(|(axis, stride)| (stride.unsigned_abs(), axis))
                        .collect::<Vec<_>>();
                    axes.sort_unstable();
                    let mut occupied_span = addressing.element_byte_width();
                    for (stride, axis) in axes {
                        if stride < occupied_span {
                            return Err(TypeError::invalid(format!(
                                "strided layout stride {} on axis {} is smaller than the {}-byte span \
                                 occupied by more minor axes and may alias array elements",
                                layout.strides()[axis],
                                axis,
                                occupied_span,
                            ))
                            .into());
                        }

                        occupied_span = (addressing.dimension(axis) - 1)
                            .checked_mul(stride)
                            .and_then(|span| occupied_span.checked_add(span))
                            .ok_or_else(|| {
                                TypeError::invalid(format!(
                                    "physical storage span for array type `{}` cannot be represented",
                                    addressing.r#type,
                                ))
                            })?;
                    }
                }

                dense_row_major
            }
        };

        // Only layouts with holes or padding can require more storage than the checked logical byte length.
        if !addressing.is_dense_row_major() {
            addressing.storage_byte_len_checked()?;
        }

        Ok(addressing)
    }

    /// Returns the static [`ArrayType`] whose storage is addressed by this descriptor.
    #[inline]
    pub fn r#type(&self) -> &ArrayType {
        &self.r#type
    }

    /// Returns `true` when the flat logical row-major element order coincides with dense, gap-free physical storage for
    /// this [`ArrayAddressing`] instance. This holds for arrays without an explicit [`Layout`], for [`Layout::Strided`]
    /// layouts whose strides equal the dense row-major byte strides, for [`Layout::Tiled`] layouts with a descending
    /// minor-to-major permutation and no tiles, and trivially for arrays without payload bytes. Callers can use this
    /// function to replace per-element addressing with bulk byte ranges and copies.
    #[inline]
    pub fn is_dense_row_major(&self) -> bool {
        self.dense_row_major
    }

    /// Returns the number of bytes used by each logical element. Every [`DataType`] occupies a whole number of bytes:
    /// sub-byte types such as [`DataType::I4`] store one element per byte, holding the value in the low bits with the
    /// unused high bits set to zero, matching the checked element types in [`elements`](crate::arrays::elements)
    /// (e.g., [`i4`](crate::arrays::elements::i4) and [`f4e2m1fn`](crate::arrays::elements::f4e2m1fn)). This unpacked
    /// representation is the padded sub-byte layout of [DLPack v1.x](https://dmlc.github.io/dlpack/latest/index.html),
    /// which NumPy and JAX also use. XLA and DLPack's packed default store two 4-bit elements per byte instead, and
    /// so sub-byte buffers are repacked once where they cross a boundary that expects packing.
    #[inline]
    pub fn element_byte_width(&self) -> usize {
        Self::element_byte_width_for_data_type(self.r#type.data_type())
    }

    /// Returns the byte width of one element of the provided [`DataType`], which is its [`DataType::bit_width`] rounded
    /// up to whole bytes. Refer to the documentation of [`element_byte_width`](Self::element_byte_width) for how
    /// sub-byte elements occupy their bytes.
    pub const fn element_byte_width_for_data_type(data_type: DataType) -> usize {
        data_type.bit_width().div_ceil(8)
    }

    /// Returns the number of logical elements in the addressed array.
    #[inline]
    pub fn element_count(&self) -> usize {
        self.r#type.element_count().unwrap().unwrap()
    }

    /// Returns the static size of the provided array axis.
    #[inline]
    fn dimension(&self, axis: usize) -> usize {
        match self.r#type.shape().dimensions()[axis] {
            Dimension::Static(dimension) => dimension,
            Dimension::Dynamic(_) => unreachable!(),
        }
    }

    /// Returns the number of bytes occupied by the encoded logical elements, excluding layout holes and padding.
    #[inline]
    pub fn logical_byte_len(&self) -> usize {
        self.logical_byte_len_checked().unwrap()
    }

    /// Returns the number of bytes required by the physical storage of the addressed array.
    #[inline]
    pub fn storage_byte_len(&self) -> usize {
        self.storage_byte_len_checked().unwrap()
    }

    /// Maps the provided logical multi-index to its flat row-major element index.
    pub fn index(&self, index: &[usize]) -> Result<usize, ProgramError> {
        self.validate_index(index)?;
        Ok(self.logical_index_unchecked(|axis| index[axis]))
    }

    /// Advances a prevalidated logical multi-index by one element in row-major order. Returns `true` when a next
    /// element exists. At the final element, it resets every coordinate to zero and returns `false`. This traversal
    /// primitive lets reference kernels retain one rank-sized coordinate buffer without duplicating an odometer or
    /// physical-layout logic. A rank-zero scalar has one logical index, `[]`, and therefore has no next index.
    pub fn advance_index(&self, index: &mut [usize]) -> bool {
        debug_assert_eq!(index.len(), self.r#type.rank());
        debug_assert!(index.iter().enumerate().all(|(axis, coordinate)| *coordinate < self.dimension(axis)));
        for axis in (0..index.len()).rev() {
            index[axis] += 1;
            if index[axis] < self.dimension(axis) {
                return true;
            }
            index[axis] = 0;
        }
        false
    }

    /// Maps a logical multi-index to the byte range occupied by its element in physical storage.
    #[inline]
    pub fn byte_range(&self, index: &[usize]) -> Result<Range<usize>, ProgramError> {
        self.validate_index(index)?;
        Ok(self.byte_range_unchecked(index))
    }

    /// Maps a prevalidated logical multi-index to its physical byte range. Relative to [`Self::byte_range`], this form
    /// avoids repeating rank and bounds checks inside reference kernels whose operation-level type inference and index
    /// construction already establish them.
    #[inline]
    pub fn byte_range_unchecked(&self, index: &[usize]) -> Range<usize> {
        debug_assert_eq!(index.len(), self.r#type.rank());
        debug_assert!(index.iter().enumerate().all(|(axis, coordinate)| *coordinate < self.dimension(axis)));
        self.byte_range_with_coordinates(|axis| index[axis])
    }

    /// Maps a prevalidated flat logical row-major index to its physical byte range.
    #[inline]
    pub fn byte_range_for_flat_index(&self, index: usize) -> Range<usize> {
        debug_assert!(index < self.element_count());

        if self.is_dense_row_major() {
            let width = self.element_byte_width();
            let start = index * width;
            return start..start + width;
        }

        self.byte_range_with_coordinates(|axis| {
            let inner = (axis + 1..self.r#type.rank()).fold(1usize, |stride, axis| stride * self.dimension(axis));
            (index / inner) % self.dimension(axis)
        })
    }

    /// Maps a contiguous flat logical element index range to its corresponding physical byte range. This operation
    /// returns an error when the logical elements are not stored contiguously in ascending physical address order.
    /// Use [`Self::ranges`] when the [`Layout`] may split a logical selection across storage ranges.
    pub fn range(&self, elements: Range<usize>) -> Result<ArrayIndexRange, ProgramError> {
        let element_count = self.element_count();
        if elements.start > elements.end || elements.end > element_count {
            return Err(TypeError::invalid(format!(
                "array element range {}..{} is out of bounds for {} elements",
                elements.start, elements.end, element_count,
            ))
            .into());
        }
        if elements.is_empty() {
            return Ok(ArrayIndexRange { elements, bytes: 0..0 });
        }
        if self.is_dense_row_major() {
            let element_byte_width = self.element_byte_width();
            let bytes = elements.start * element_byte_width..elements.end * element_byte_width;
            return Ok(ArrayIndexRange { elements, bytes });
        }
        let first_bytes = self.byte_range_for_flat_index(elements.start);
        let byte_start = first_bytes.start;
        let mut byte_end = first_bytes.end;
        for element in elements.start + 1..elements.end {
            let element_bytes = self.byte_range_for_flat_index(element);
            if element_bytes.start != byte_end {
                return Err(TypeError::invalid(format!(
                    "logical array element range {}..{} is not contiguous in physical storage",
                    elements.start, elements.end,
                ))
                .into());
            }
            byte_end = element_bytes.end;
        }
        let bytes = byte_start..byte_end;
        Ok(ArrayIndexRange { elements, bytes })
    }

    /// Returns an [`Iterator`] over the contiguous storage ranges covered by a multidimensional slice.
    /// `axes` contains one [`ArraySliceAxis`] for each logical array axis.
    #[inline]
    pub fn ranges<'a>(&'a self, axes: &'a [ArraySliceAxis]) -> Result<ArrayIndexRanges<'a>, ProgramError> {
        let element_count = self.selection_element_count(axes)?;

        // In dense storage, complete trailing axes and the contiguous axis before them form one block. Such a block is
        // mapped as a whole. Its size divides the element count and cannot overflow because the selection is not empty.
        let mut block_element_count = 1;
        if self.is_dense_row_major() && element_count > 0 {
            for (axis, slice_axis) in axes.iter().enumerate().rev() {
                if slice_axis.size > 1 && slice_axis.stride != 1 {
                    break;
                }
                block_element_count *= slice_axis.size;
                if slice_axis.size != self.dimension(axis) {
                    break;
                }
            }
        }

        Ok(ArrayIndexRanges {
            addressing: self,
            axes,
            element_count,
            block_element_count,
            blocks: 0..element_count / block_element_count,
            pending: None,
        })
    }

    /// Returns the maximal contiguous ranges of flat logical element indices selected by `axes` in row-major order.
    /// Provide one [`ArraySliceAxis`] per array dimension. The iterator combines adjacent logical indices even when
    /// their physical storage is disjoint. Use [`Self::ranges`] when the corresponding byte ranges must be contiguous.
    ///
    /// A scalar yields `0..1` and an empty selection yields no ranges. The iterator borrows only `axes` and uses
    /// space proportional to the number of dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::Type`] if the number of axes differs from the array rank, a stride is zero,
    /// or a selected index is out of bounds or overflows `usize`.
    pub fn logical_element_ranges<'a>(
        &self,
        axes: &'a [ArraySliceAxis],
    ) -> Result<impl Iterator<Item = Range<usize>> + use<'a>, ProgramError> {
        if self.selection_element_count(axes)? == 0 {
            return Ok(LogicalElementRanges {
                axes: &[],
                outer_strides: Vec::new(),
                coordinates: Vec::new(),
                inner_base: 0,
                contiguous_count: 0,
                pending: None,
                exhausted: true,
            });
        }

        // Fold complete trailing axes into one contiguous block. The checked array size bounds all strides
        // because the selection is non-empty.
        let mut split = axes.len();
        let mut row_stride = 1;
        let mut contiguous_count = 1;
        let mut inner_base = 0;

        while split > 0 {
            let extent = self.dimension(split - 1);
            let axis = axes[split - 1];
            if axis.start() == 0 && axis.size() == extent && (extent == 1 || axis.stride() == 1) {
                split -= 1;
                row_stride *= extent;
                contiguous_count = row_stride;
            } else {
                break;
            }
        }

        // A contiguous partial axis can extend the block. Each preceding singleton axis only shifts its start.
        if split > 0 && (axes[split - 1].size() == 1 || axes[split - 1].stride() == 1) {
            let extent = self.dimension(split - 1);
            split -= 1;
            inner_base = axes[split].start() * row_stride;
            contiguous_count *= axes[split].size();
            row_stride *= extent;
        }

        while split > 0 && axes[split - 1].size() == 1 {
            let extent = self.dimension(split - 1);
            split -= 1;
            inner_base += axes[split].start() * row_stride;
            row_stride *= extent;
        }

        let mut outer_strides = vec![0; split];
        for axis in (0..split).rev() {
            outer_strides[axis] = row_stride;
            row_stride *= self.dimension(axis);
        }

        Ok(LogicalElementRanges {
            axes: &axes[..split],
            outer_strides,
            coordinates: vec![0; split],
            inner_base,
            contiguous_count,
            pending: None,
            exhausted: false,
        })
    }

    /// Validates that `bytes` is a complete physical storage buffer for this [`ArrayAddressing`] instance's
    /// [`ArrayType`]. Validation covers the [`Layout`]-derived storage length, every logical element's
    /// [`DataType`]-specific byte encoding, and the requirement that layout "holes" and tile padding contain
    /// only zero bytes.
    pub fn validate_storage_bytes(&self, bytes: &[u8]) -> Result<(), ProgramError> {
        if bytes.len() != self.storage_byte_len() {
            return Err(TypeError::invalid(format!(
                "array type `{}` requires {} physical storage bytes but got {}",
                self.r#type,
                self.storage_byte_len(),
                bytes.len(),
            ))
            .into());
        }

        if self.is_dense_row_major() {
            // Dense storage has no holes or padding, so its chunks are the element encodings in logical order.
            // Arrays without payload bytes have nothing to check.
            if self.element_byte_width() != 0 {
                for (element, element_bytes) in bytes.chunks_exact(self.element_byte_width()).enumerate() {
                    validate_element_bytes(self.r#type.data_type(), element, element_bytes)?;
                }
            }
            return Ok(());
        }

        let mut logical_non_zero_byte_count = 0usize;
        for element in 0..self.element_count() {
            let element_bytes = &bytes[self.byte_range_for_flat_index(element)];
            validate_element_bytes(self.r#type.data_type(), element, element_bytes)?;
            logical_non_zero_byte_count += element_bytes.iter().filter(|byte| **byte != 0).count();
        }

        // Validated layouts have disjoint element ranges. Any non-zero byte not counted inside those ranges must
        // therefore belong to a layout hole or tile padding.
        if bytes.iter().filter(|byte| **byte != 0).count() != logical_non_zero_byte_count {
            return Err(TypeError::invalid("array layout holes and tile padding must contain zero bytes").into());
        }

        Ok(())
    }

    /// Returns a borrowed display of the values in `bytes` using the same logical element order and formatting as
    /// [`Array`](crate::Array). Formatting decodes each element from its physical storage.
    ///
    /// # Parameters
    ///
    ///   - `bytes`: Complete physical storage in the layout of this descriptor.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if [`Self::validate_storage_bytes`] rejects the storage.
    #[inline]
    pub fn display_storage(&self, bytes: &[u8]) -> Result<impl Display, ProgramError> {
        self.validate_storage_bytes(bytes)?;
        Ok(self.display_storage_unchecked(bytes))
    }

    /// Returns a borrowed display of the values in `bytes` without validating them, which [`Self::display_storage`]
    /// does first. `bytes` must be storage that [`Self::validate_storage_bytes`] accepts (e.g., the storage of an
    /// [`Array`](crate::Array), which is validated when the array is created). The display renders the storage in
    /// logical row-major order. A scalar renders as one element, and every dimension adds one bracketed level. Real
    /// floating-point elements use debug formatting, so that integral values keep a decimal point (e.g., `1.0`
    /// rather than `1`) and the element type stays apparent in diagnostics.
    pub(super) fn display_storage_unchecked(&self, bytes: &[u8]) -> impl Display {
        std::fmt::from_fn(move |formatter| {
            let data_type = self.r#type.data_type();
            if matches!(data_type, DataType::Token | DataType::Zero) {
                return self.fmt_elements(formatter, |formatter, _| {
                    formatter.write_str(if data_type == DataType::Token { "token" } else { "zero" })
                });
            }

            match data_type {
                // Debug formatting keeps the decimal point of integral values, as the documentation
                // of this function says.
                DataType::F32 => self.fmt_elements(formatter, |formatter, element| {
                    let value = f32::decode(&bytes[self.byte_range_for_flat_index(element)]);
                    write!(formatter, "{value:?}")
                }),
                DataType::F64 => self.fmt_elements(formatter, |formatter, element| {
                    let value = f64::decode(&bytes[self.byte_range_for_flat_index(element)]);
                    write!(formatter, "{value:?}")
                }),
                _ => dispatch_on_array_element_type!(data_type, |Element| {
                    self.fmt_elements(formatter, |formatter, element| {
                        let value = Element::decode(&bytes[self.byte_range_for_flat_index(element)]);
                        Display::fmt(&value, formatter)
                    })
                }),
            }
        })
    }

    /// Formats elements in logical row-major order with one level of brackets per dimension. The caller can decode
    /// values on demand when their storage encoding differs from that of an [`Array`](crate::Array).
    ///
    /// # Parameters
    ///
    ///   - `writer`: Sink for the formatted array.
    ///   - `write_element_fn`: Writes the element at the given flat logical index to the same sink.
    ///
    /// # Errors
    ///
    /// Returns the first error from the writer or from `write_element_fn`.
    pub fn fmt_elements<W: std::fmt::Write, E: From<std::fmt::Error>>(
        &self,
        writer: &mut W,
        mut write_element_fn: impl FnMut(&mut W, usize) -> Result<(), E>,
    ) -> Result<(), E> {
        /// Writes the remaining dimensions, advancing the flat index at each leaf.
        fn write_dimensions<W: std::fmt::Write, E: From<std::fmt::Error>>(
            writer: &mut W,
            dimensions: &[Dimension],
            flat_index: &mut usize,
            write_element_fn: &mut impl FnMut(&mut W, usize) -> Result<(), E>,
        ) -> Result<(), E> {
            let Some((dimension, nested_dimensions)) = dimensions.split_first() else {
                let index = *flat_index;
                *flat_index += 1;
                return write_element_fn(writer, index);
            };
            let Dimension::Static(extent) = dimension else {
                unreachable!("materialized arrays always have static shapes")
            };
            writer.write_char('[')?;
            for index in 0..*extent {
                if index > 0 {
                    writer.write_str(", ")?;
                }
                write_dimensions(writer, nested_dimensions, flat_index, write_element_fn)?;
            }
            writer.write_char(']')?;
            Ok(())
        }

        let mut flat_index = 0;
        write_dimensions(writer, self.r#type.shape().dimensions(), &mut flat_index, &mut write_element_fn)
    }

    /// Allocates zero-filled storage, including holes and padding. A layout can describe a span that fits in
    /// [`usize`] but exceeds the maximum byte capacity of a host [`Vec`]. Reject such a span before allocation.
    pub(crate) fn allocate_storage(&self) -> Result<Vec<u8>, ProgramError> {
        let bytes = self.storage_byte_len();
        if bytes > isize::MAX as usize {
            return Err(TypeError::invalid(format!(
                "array type `{}` requires more storage bytes than the host can allocate",
                self.r#type,
            ))
            .into());
        }
        Ok(vec![0; bytes])
    }

    /// Returns the checked logical payload byte length, rejecting static element counts or byte lengths
    /// that do not fit in [`usize`].
    fn logical_byte_len_checked(&self) -> Result<usize, ProgramError> {
        self.r#type
            .element_count()
            .ok()
            .flatten()
            .and_then(|element_count| element_count.checked_mul(self.element_byte_width()))
            .ok_or_else(|| {
                TypeError::invalid(format!("array type `{}` requires more bytes than can be represented", self.r#type))
                    .into()
            })
    }

    /// Returns the checked physical storage byte length.
    fn storage_byte_len_checked(&self) -> Result<usize, ProgramError> {
        let element_byte_width = self.element_byte_width();
        match self.r#type.layout().filter(|_| !self.is_dense_row_major()) {
            Some(Layout::Strided(layout)) => {
                let span = layout.strides().iter().enumerate().try_fold(0usize, |span, (axis, stride)| {
                    (self.dimension(axis) - 1)
                        .checked_mul(stride.unsigned_abs())
                        .and_then(|axis_span| span.checked_add(axis_span))
                        .ok_or_else(|| {
                            TypeError::invalid(format!(
                                "physical storage span for array type `{}` cannot be represented",
                                self.r#type,
                            ))
                        })
                })?;
                span.checked_add(element_byte_width).ok_or_else(|| {
                    TypeError::invalid(format!(
                        "physical storage span for array type `{}` cannot be represented",
                        self.r#type,
                    ))
                    .into()
                })
            }
            Some(Layout::Tiled(layout)) if !layout.tiles().is_empty() => {
                let level = layout.tiles().len();
                let dimension_count = self.tiled_dimension_count(layout, level);
                let padded_element_count = (0..dimension_count).try_fold(1usize, |count, position| {
                    count.checked_mul(self.tiled_component(layout, level, position, &|_| 0)?.1)
                });
                padded_element_count.and_then(|count| count.checked_mul(element_byte_width)).ok_or_else(|| {
                    TypeError::invalid(format!(
                        "physical storage span for array type `{}` cannot be represented",
                        self.r#type,
                    ))
                    .into()
                })
            }
            _ => {
                // A permutation without tiles changes the element order but leaves the storage size unchanged.
                self.logical_byte_len_checked()
            }
        }
    }

    /// Validates the provided logical multi-index is within bounds for the underlying array.
    fn validate_index(&self, index: &[usize]) -> Result<(), ProgramError> {
        let rank = self.r#type.rank();
        if index.len() != rank {
            return Err(TypeError::invalid(format!(
                "array index rank {} does not match array rank {}",
                index.len(),
                rank,
            ))
            .into());
        }
        for (axis, coordinate) in index.iter().enumerate() {
            let dimension = self.dimension(axis);
            if *coordinate >= dimension {
                return Err(TypeError::invalid(format!(
                    "array index {coordinate} on axis {axis} is out of bounds for dimension size {dimension}",
                ))
                .into());
            }
        }
        Ok(())
    }

    /// Validates one slice axis per array dimension and returns the number of selected logical elements.
    fn selection_element_count(&self, axes: &[ArraySliceAxis]) -> Result<usize, ProgramError> {
        let rank = self.r#type.rank();
        if axes.len() != rank {
            return Err(TypeError::invalid(format!(
                "array selection for rank {} requires {} slice axes but got {}",
                rank,
                rank,
                axes.len(),
            ))
            .into());
        }

        let mut empty = false;
        for (axis, slice_axis) in axes.iter().enumerate() {
            if slice_axis.stride == 0 {
                return Err(
                    TypeError::invalid(format!("array selection stride must be positive on axis {axis}")).into()
                );
            }

            let dimension = self.dimension(axis);
            if slice_axis.size == 0 {
                empty = true;
                if slice_axis.start > dimension {
                    return Err(TypeError::invalid(format!(
                        "empty array selection starts at {} on axis {}, past dimension size {}",
                        slice_axis.start, axis, dimension,
                    ))
                    .into());
                }
                continue;
            }

            let last = (slice_axis.size - 1)
                .checked_mul(slice_axis.stride)
                .and_then(|offset| slice_axis.start.checked_add(offset))
                .ok_or_else(|| {
                    TypeError::invalid(format!("array selection index calculation overflowed on axis {axis}"))
                })?;
            if last >= dimension {
                return Err(TypeError::invalid(format!(
                    "array selection reaches index {last} on axis {axis}, past dimension size {dimension}",
                ))
                .into());
            }
        }

        // A non-empty selection cannot contain more coordinates than the array itself, whose checked element count is
        // representable. Avoid multiplying irrelevant huge dimensions after any zero selection size.
        let element_count =
            if empty { 0 } else { axes.iter().try_fold(1usize, |count, axis| count.checked_mul(axis.size)).unwrap() };

        Ok(element_count)
    }

    /// Returns a flat row-major index without validating its coordinates. `coordinate_fn` is called with each logical
    /// axis and must return the selected coordinate along that axis.
    fn logical_index_unchecked<CoordinateFn: Fn(usize) -> usize>(&self, coordinate_fn: CoordinateFn) -> usize {
        let mut index = 0usize;
        for axis in 0..self.r#type.rank() {
            index = index * self.dimension(axis) + coordinate_fn(axis);
        }
        index
    }

    /// Returns a physical byte range without validating its coordinates. `coordinate_fn` is called with each logical
    /// axis and must return the selected coordinate along that axis.
    fn byte_range_with_coordinates<CoordinateFn: Fn(usize) -> usize>(
        &self,
        coordinate_fn: CoordinateFn,
    ) -> Range<usize> {
        let start = self.byte_offset_unchecked(coordinate_fn);
        start..start + self.element_byte_width()
    }

    /// Returns a physical byte offset without validating its coordinates. `coordinate_fn` is called with each logical
    /// axis and must return the selected coordinate along that axis.
    fn byte_offset_unchecked<CoordinateFn: Fn(usize) -> usize>(&self, coordinate_fn: CoordinateFn) -> usize {
        let element_byte_width = self.element_byte_width();
        if element_byte_width == 0 {
            return 0;
        }
        match self.r#type.layout() {
            None => self.logical_index_unchecked(coordinate_fn) * element_byte_width,
            Some(Layout::Strided(layout)) => {
                let mut offset = layout.strides().iter().enumerate().fold(0usize, |offset, (axis, stride)| {
                    if *stride < 0 { offset + (self.dimension(axis) - 1) * stride.unsigned_abs() } else { offset }
                });
                for (axis, stride) in layout.strides().iter().enumerate() {
                    let delta = coordinate_fn(axis) * stride.unsigned_abs();
                    if *stride < 0 {
                        offset -= delta;
                    } else {
                        offset += delta;
                    }
                }
                offset
            }
            Some(Layout::Tiled(layout)) => {
                let level = layout.tiles().len();
                let dimension_count = self.tiled_dimension_count(layout, level);
                let mut element = 0usize;
                for position in 0..dimension_count {
                    let (component, bound) = self.tiled_component(layout, level, position, &coordinate_fn).unwrap();
                    element = element.checked_mul(bound).and_then(|element| element.checked_add(component)).unwrap();
                }
                element * element_byte_width
            }
        }
    }

    /// Returns the number of physical dimensions after applying the first `level` nested tiles. Every applied tile
    /// removes its input dimensions and adds one tile-count and one within-tile dimension per sized tile dimension.
    fn tiled_dimension_count(&self, layout: &TiledLayout, level: usize) -> usize {
        layout.tiles()[..level].iter().fold(self.r#type.rank(), |count, tile| {
            count - tile.dimensions().len()
                + 2 * tile.dimensions().iter().filter(|dimension| dimension.is_sized()).count()
        })
    }

    /// Evaluates the physical coordinate and dimension bound at `position` after applying the first `level` nested
    /// tiles, with positions ordering physical dimensions from most major to most minor. At level zero, positions map
    /// logical dimensions through the layout's minor-to-major permutation. Each tile level then passes its untiled
    /// prefix dimensions through unchanged and replaces the tiled suffix with the tile-count coordinates of all sized
    /// tile dimensions followed by their within-tile coordinates, where each sized tile dimension first absorbs the
    /// run of [`TileDimension::Combined`] dimensions immediately preceding it. Returns [`None`] when an intermediate
    /// coordinate or bound does not fit in [`usize`]. `coordinate_fn` is called with a logical axis and must return
    /// the selected coordinate along that axis.
    fn tiled_component<CoordinateFn: Fn(usize) -> usize>(
        &self,
        layout: &TiledLayout,
        level: usize,
        position: usize,
        coordinate_fn: &CoordinateFn,
    ) -> Option<(usize, usize)> {
        if level == 0 {
            let axis = layout.minor_to_major()[self.r#type.rank() - 1 - position];
            return Some((coordinate_fn(axis), self.dimension(axis)));
        }
        let tile = &layout.tiles()[level - 1];
        let prior_count = self.tiled_dimension_count(layout, level - 1);
        let prefix_count = prior_count - tile.dimensions().len();
        if position < prefix_count {
            return self.tiled_component(layout, level - 1, position, coordinate_fn);
        }
        let sized_count = tile.dimensions().iter().filter(|dimension| dimension.is_sized()).count();
        let tiled_position = position - prefix_count;
        let group = tiled_position % sized_count;
        let within_tile = tiled_position >= sized_count;
        let (start, end, tile_size) = Self::tile_group(tile, group);
        let mut combined_coordinate = 0usize;
        let mut combined_bound = 1usize;
        for prior_position in prefix_count + start..prefix_count + end {
            let (component, bound) = self.tiled_component(layout, level - 1, prior_position, coordinate_fn)?;
            combined_coordinate = combined_coordinate.checked_mul(bound)?.checked_add(component)?;
            combined_bound = combined_bound.checked_mul(bound)?;
        }
        if within_tile {
            Some((combined_coordinate % tile_size, tile_size))
        } else {
            Some((combined_coordinate / tile_size, combined_bound.div_ceil(tile_size)))
        }
    }

    /// Returns the tiled-dimension positions absorbed by the `group`-th sized dimension of `tile` as a `(start, end,
    /// size)` tuple, where `start..end` spans the combined dimensions preceding the sized dimension together with the
    /// sized dimension itself.
    fn tile_group(tile: &Tile, group: usize) -> (usize, usize, usize) {
        let mut start = 0usize;
        let mut current_group = 0usize;
        for (position, dimension) in tile.dimensions().iter().enumerate() {
            if let TileDimension::Sized(size) = dimension {
                if current_group == group {
                    return (start, position + 1, *size);
                }
                current_group += 1;
                start = position + 1;
            }
        }

        // Layout validation ensures that every tile ends in a sized dimension, while callers compute `group` modulo
        // the number of sized dimensions. The loop must therefore return upon visiting the requested sized dimension.
        unreachable!()
    }
}

/// Selection of logical coordinates along one array axis. It selects `start + index * stride` for every `index` in
/// `0..size`. A [`Range<usize>`] converts to a unit-stride selection of the same coordinates. An empty or reversed
/// range converts to an empty selection beginning at the range's start.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Parameter, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArraySliceAxis {
    /// First selected logical coordinate.
    start: usize,

    /// Number of selected logical coordinates.
    size: usize,

    /// Distance between consecutive selected logical coordinates.
    stride: usize,
}

impl ArraySliceAxis {
    /// Creates a new [`ArraySliceAxis`].
    ///
    /// # Parameters
    ///
    ///   - `start`: first selected logical coordinate.
    ///   - `size`: number of selected logical coordinates.
    ///   - `stride`: distance between consecutive selected logical coordinates.
    pub const fn new(start: usize, size: usize, stride: usize) -> Self {
        Self { start, size, stride }
    }

    /// Returns the first selected logical coordinate.
    pub const fn start(self) -> usize {
        self.start
    }

    /// Returns the number of selected logical coordinates.
    pub const fn size(self) -> usize {
        self.size
    }

    /// Returns the distance between consecutive selected logical coordinates.
    pub const fn stride(self) -> usize {
        self.stride
    }
}

impl From<Range<usize>> for ArraySliceAxis {
    #[inline]
    fn from(range: Range<usize>) -> Self {
        Self::new(range.start, range.end.saturating_sub(range.start), 1)
    }
}

/// One contiguous logical element range in an array and its corresponding physical byte range.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArrayIndexRange {
    /// Contiguous flat logical element range.
    elements: Range<usize>,

    /// Physical byte range containing `elements`.
    bytes: Range<usize>,
}

impl ArrayIndexRange {
    /// Returns the contiguous flat logical element range.
    #[inline]
    pub fn elements(&self) -> Range<usize> {
        self.elements.clone()
    }

    /// Returns the physical byte range containing [`Self::elements`].
    #[inline]
    pub fn bytes(&self) -> Range<usize> {
        self.bytes.clone()
    }
}

/// Allocation-free [`Iterator`] over the contiguous [`ArrayIndexRange`]s that make up one logical array slice. Elements
/// are visited in logical row-major slice order. Consecutive logical elements are coalesced only when their physical
/// byte ranges are also consecutive in ascending address order, so dense slices use bulk ranges while strided,
/// permuted, reversed, and tiled layouts split exactly where their storage does.
///
/// The iterator borrows its slice metadata and tracks its position as one flat block index. In dense row-major storage
/// a block spans the complete trailing axes and a contiguous run of the preceding axis. A strided innermost selection
/// or a different storage layout requires mapping each element separately. The iterator allocates nothing, and every
/// fallible rank, bounds, stride, and overflow check happens during construction.
#[derive(Clone, Debug)]
pub struct ArrayIndexRanges<'a> {
    /// [`ArrayAddressing`] used to map each emitted logical range to physical storage.
    addressing: &'a ArrayAddressing,

    /// Selection along each logical array axis.
    axes: &'a [ArraySliceAxis],

    /// Total number of logical elements selected by this slice.
    element_count: usize,

    /// Number of consecutive logical elements in each block, which are also consecutive in physical storage.
    block_element_count: usize,

    /// Flat indices of the blocks that have not yet been mapped to physical storage.
    blocks: Range<usize>,

    /// First non-coalesced block already read while constructing the previous output range.
    pending: Option<ArrayIndexRange>,
}

impl ArrayIndexRanges<'_> {
    /// Returns the total number of selected logical elements across all emitted ranges.
    #[inline]
    pub fn element_count(&self) -> usize {
        self.element_count
    }

    /// Maps one block to its logical and physical ranges.
    fn block_range(&self, block: usize) -> ArrayIndexRange {
        let ordinal = block * self.block_element_count;
        let coordinate = |axis: usize| {
            let inner = self.axes[axis + 1..].iter().map(|axis| axis.size).product::<usize>();
            let position = (ordinal / inner) % self.axes[axis].size;
            self.axes[axis].start + position * self.axes[axis].stride
        };
        let element = self.addressing.logical_index_unchecked(coordinate);
        let width = self.addressing.element_byte_width();
        let byte = if self.addressing.is_dense_row_major() {
            element * width
        } else {
            self.addressing.byte_offset_unchecked(coordinate)
        };
        let byte_count = self.block_element_count * width;
        ArrayIndexRange { elements: element..element + self.block_element_count, bytes: byte..byte + byte_count }
    }
}

impl Iterator for ArrayIndexRanges<'_> {
    type Item = ArrayIndexRange;

    fn next(&mut self) -> Option<Self::Item> {
        let mut range = self.pending.take().or_else(|| self.blocks.next().map(|block| self.block_range(block)))?;
        while let Some(block) = self.blocks.next() {
            let next = self.block_range(block);
            if next.elements.start == range.elements.end && next.bytes.start == range.bytes.end {
                range.elements.end = next.elements.end;
                range.bytes.end = next.bytes.end;
            } else {
                self.pending = Some(next);
                break;
            }
        }
        Some(range)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.blocks.len() + usize::from(self.pending.is_some());
        (usize::from(remaining > 0), Some(remaining))
    }
}

/// [`Iterator`] over the maximal contiguous flat row-major element index ranges selected by one array slice,
/// independent of the array's physical storage [`Layout`].
struct LogicalElementRanges<'a> {
    /// Outer slice axes whose selected coordinates are enumerated in row-major order.
    axes: &'a [ArraySliceAxis],

    /// Flat row-major element strides of the underlying array for each axis in `axes`.
    outer_strides: Vec<usize>,

    /// Current coordinate index within `0..axes[axis].size()` for each outer axis.
    coordinates: Vec<usize>,

    /// Flat logical element offset of the coalesced inner suffix relative to each outer coordinate offset.
    inner_base: usize,

    /// Number of contiguous flat logical elements in the coalesced inner suffix for each outer coordinate.
    contiguous_count: usize,

    /// First non-coalesced range already computed while coalescing the previous output range.
    pending: Option<Range<usize>>,

    /// Whether every outer multi-index coordinate has already been visited by [`Self::next_block`].
    exhausted: bool,
}

impl LogicalElementRanges<'_> {
    /// Advances the outer multi-index by one step in row-major order and returns its contiguous inner element range.
    fn next_block(&mut self) -> Option<Range<usize>> {
        if self.exhausted {
            return None;
        }

        let mut outer_offset = 0;
        for ((axis, &stride), &position) in self.axes.iter().zip(&self.outer_strides).zip(&self.coordinates) {
            outer_offset += (axis.start() + position * axis.stride()) * stride;
        }

        let start = outer_offset + self.inner_base;
        let range = start..start + self.contiguous_count;

        for axis in (0..self.axes.len()).rev() {
            self.coordinates[axis] += 1;
            if self.coordinates[axis] < self.axes[axis].size() {
                return Some(range);
            }
            self.coordinates[axis] = 0;
        }

        self.exhausted = true;

        Some(range)
    }
}

impl Iterator for LogicalElementRanges<'_> {
    type Item = Range<usize>;

    fn next(&mut self) -> Option<Self::Item> {
        let mut range = self.pending.take().or_else(|| self.next_block())?;
        while let Some(next) = self.next_block() {
            if next.start == range.end {
                range.end = next.end;
            } else {
                self.pending = Some(next);
                break;
            }
        }
        Some(range)
    }
}

#[allow(clippy::reversed_empty_ranges)]
#[cfg(test)]
mod tests {
    use std::fmt::Write;

    use pretty_assertions::assert_eq;

    use crate::arrays::types::arrays::ArrayType;
    use crate::arrays::types::data::DataType;
    use crate::arrays::types::dimensions::{Dimension, DimensionBounds, DimensionVariable, Shape};
    use crate::arrays::types::layouts::{Layout, StridedLayout, Tile, TileDimension, TiledLayout};
    use crate::programs::{ProgramError, TypeError};

    use super::*;

    #[test]
    fn test_array_addressing() {
        let r#type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(2), Dimension::Static(3)]));
        let addressing = ArrayAddressing::new(r#type.clone()).unwrap();
        assert_eq!(addressing.r#type(), &r#type);
        assert_eq!(addressing.element_byte_width(), 4);
        assert_eq!(addressing.element_count(), 6);
        assert_eq!(addressing.logical_byte_len(), 24);
        assert_eq!(addressing.storage_byte_len(), 24);
        assert_eq!(addressing.index(&[0, 0]), Ok(0));
        assert_eq!(addressing.index(&[1, 2]), Ok(5));
        assert_eq!(addressing.byte_range(&[1, 2]), Ok(20..24));
        assert_eq!(addressing.byte_range_unchecked(&[1, 2]), 20..24);
        let range = addressing.range(1..4).unwrap();
        assert_eq!(range.elements(), 1..4);
        assert_eq!(range.bytes(), 4..16);
        assert!(addressing.is_dense_row_major());

        // Dense storage validates by length and per-element encoding alone.
        assert_eq!(addressing.validate_storage_bytes(&[0; 24]), Ok(()));
        assert!(matches!(
            addressing.validate_storage_bytes(&[0; 23]),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "array type `f32[2, 3]` requires 24 physical storage bytes but got 23",
        ));
        let booleans =
            ArrayAddressing::new(ArrayType::new(DataType::Boolean, Shape::new(vec![Dimension::Static(2)]))).unwrap();
        assert_eq!(booleans.validate_storage_bytes(&[1, 0]), Ok(()));
        assert!(matches!(
            booleans.validate_storage_bytes(&[0, 2]),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "array element 1 has invalid `bool` byte encoding [2]",
        ));

        let mut index = vec![0, 0];
        assert!(addressing.advance_index(&mut index));
        assert_eq!(index, vec![0, 1]);
        assert!(addressing.advance_index(&mut index));
        assert_eq!(index, vec![0, 2]);
        assert!(addressing.advance_index(&mut index));
        assert_eq!(index, vec![1, 0]);
        assert!(addressing.advance_index(&mut index));
        assert_eq!(index, vec![1, 1]);
        assert!(addressing.advance_index(&mut index));
        assert_eq!(index, vec![1, 2]);
        assert!(!addressing.advance_index(&mut index));
        assert_eq!(index, vec![0, 0]);

        // Scalar and empty shapes have well-defined addressing, including empty shapes whose irrelevant suffix
        // products would overflow an ordinary row-major-stride calculation.
        let scalar = ArrayAddressing::new(ArrayType::scalar(DataType::C128)).unwrap();
        assert_eq!(scalar.element_count(), 1);
        assert_eq!(scalar.logical_byte_len(), 16);
        assert_eq!(scalar.storage_byte_len(), 16);
        assert_eq!(scalar.validate_storage_bytes(&[0; 16]), Ok(()));
        assert!(!scalar.advance_index(&mut []));
        assert_eq!(scalar.index(&[]), Ok(0));
        let empty = ArrayAddressing::new(ArrayType::new(
            DataType::C128,
            Shape::new(vec![Dimension::Static(0), Dimension::Static(usize::MAX), Dimension::Static(usize::MAX)]),
        ))
        .unwrap();
        assert_eq!(empty.element_count(), 0);
        assert_eq!(empty.logical_byte_len(), 0);
        assert_eq!(empty.storage_byte_len(), 0);
        assert_eq!(empty.validate_storage_bytes(&[]), Ok(()));

        // Malformed external indices and unmaterializable types fail before payload access.
        assert!(matches!(
            addressing.index(&[0]),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "array index rank 1 does not match array rank 2",
        ));
        assert!(matches!(
            addressing.index(&[2, 0]),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "array index 2 on axis 0 is out of bounds for dimension size 2",
        ));
        assert!(matches!(
            addressing.range(4..3),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "array element range 4..3 is out of bounds for 6 elements",
        ));
        assert!(matches!(
            addressing.range(5..7),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "array element range 5..7 is out of bounds for 6 elements",
        ));
        let dynamic = ArrayType::new(
            DataType::F32,
            Shape::new(vec![Dimension::Dynamic(DimensionVariable::new("dynamic", DimensionBounds::unbounded()))]),
        );
        assert!(matches!(
            ArrayAddressing::new(dynamic),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "cannot materialize a value of dynamically sized type `f32[dynamic]`; dynamically \
                               shaped values exist only in array programs over `ArrayIrOperation`",
        ));
        let oversized = ArrayType::new(DataType::C128, Shape::new(vec![Dimension::Static(usize::MAX)]));
        assert!(matches!(
            ArrayAddressing::new(oversized),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == format!("array type `c128[{}]` requires more bytes than can be represented", usize::MAX),
        ));

        // Element counts that overflow before the byte multiplication are rejected instead of panicking.
        let overflowing_element_count =
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(usize::MAX), Dimension::Static(2)]));
        assert!(matches!(
            ArrayAddressing::new(overflowing_element_count.clone()),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == format!(
                    "array type `{overflowing_element_count}` requires more bytes than can be represented",
                ),
        ));
    }

    #[test]
    fn test_array_addressing_allocate_storage() {
        let vector = ArrayType::new_static(DataType::U8, [2]);
        let strided = vector.clone().with_layout(Layout::Strided(StridedLayout::new(vec![2])));
        assert_eq!(ArrayAddressing::new(strided).unwrap().allocate_storage(), Ok(vec![0; 3]));

        let oversized = vector.with_layout(Layout::Strided(StridedLayout::new(vec![isize::MAX])));
        let addressing = ArrayAddressing::new(oversized.clone()).unwrap();
        assert_eq!(addressing.storage_byte_len(), isize::MAX as usize + 1);
        assert_eq!(
            addressing.allocate_storage(),
            Err(ProgramError::Type(TypeError::invalid(format!(
                "array type `{oversized}` requires more storage bytes than the host can allocate",
            )))),
        );
    }

    #[test]
    fn test_array_strided_addressing() {
        let r#type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(2), Dimension::Static(3)]));

        // Positive byte strides preserve an inner contiguous row while leaving a four-byte hole between rows.
        let positive =
            ArrayAddressing::new(r#type.clone().with_layout(Layout::Strided(StridedLayout::new(vec![16, 4])))).unwrap();
        assert_eq!(positive.logical_byte_len(), 24);
        assert_eq!(positive.storage_byte_len(), 28);
        assert_eq!(positive.byte_range(&[0, 0]), Ok(0..4));
        assert_eq!(positive.byte_range(&[0, 2]), Ok(8..12));
        assert_eq!(positive.byte_range(&[1, 0]), Ok(16..20));
        assert_eq!(positive.byte_range(&[1, 2]), Ok(24..28));
        assert_eq!(positive.range(0..3), Ok(ArrayIndexRange { elements: 0..3, bytes: 0..12 }));
        assert!(matches!(
            positive.range(0..6),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "logical array element range 0..6 is not contiguous in physical storage",
        ));

        // Negative byte strides derive a base offset at the opposite end of storage without changing logical order.
        let negative =
            ArrayAddressing::new(r#type.clone().with_layout(Layout::Strided(StridedLayout::new(vec![-16, 4]))))
                .unwrap();
        assert_eq!(negative.storage_byte_len(), 28);
        assert_eq!(negative.byte_range(&[0, 0]), Ok(16..20));
        assert_eq!(negative.byte_range(&[0, 2]), Ok(24..28));
        assert_eq!(negative.byte_range(&[1, 0]), Ok(0..4));
        assert_eq!(negative.byte_range(&[1, 2]), Ok(8..12));
        assert_eq!(negative.byte_range_for_flat_index(3), 0..4);

        // Permuted byte strides make the first logical axis physically minor.
        let permuted =
            ArrayAddressing::new(r#type.clone().with_layout(Layout::Strided(StridedLayout::new(vec![4, 8])))).unwrap();
        assert_eq!(permuted.storage_byte_len(), 24);
        assert_eq!(permuted.byte_range(&[0, 1]), Ok(8..12));
        assert_eq!(permuted.byte_range(&[1, 0]), Ok(4..8));

        // Only strides that exactly reproduce dense row-major storage qualify for bulk dense addressing.
        let dense =
            ArrayAddressing::new(r#type.clone().with_layout(Layout::Strided(StridedLayout::new(vec![12, 4])))).unwrap();
        assert!(dense.is_dense_row_major());
        assert_eq!(dense.byte_range_for_flat_index(3), 12..16);
        assert_eq!(dense.range(0..6), Ok(ArrayIndexRange { elements: 0..6, bytes: 0..24 }));
        assert!(!positive.is_dense_row_major());
        assert!(!negative.is_dense_row_major());
        assert!(!permuted.is_dense_row_major());

        // Empty arrays are dense even when the strides for a non-empty suffix would overflow.
        let empty = ArrayType::new_static(DataType::F32, [0, usize::MAX])
            .with_layout(Layout::Strided(StridedLayout::new(vec![0, 4])));
        let empty = ArrayAddressing::new(empty).unwrap();
        assert!(empty.is_dense_row_major());
        assert_eq!(empty.storage_byte_len(), 0);

        // Storage validation covers the physical span, so the hole between rows must be present and zero,
        // while element bytes may hold any valid encoding.
        let mut bytes = vec![0; 28];
        bytes[0..12].fill(0xFF);
        bytes[16..28].fill(0xFF);
        assert_eq!(positive.validate_storage_bytes(&bytes), Ok(()));
        assert_eq!(negative.validate_storage_bytes(&bytes), Ok(()));
        assert_eq!(dense.validate_storage_bytes(&[0xFF; 24]), Ok(()));
        assert!(matches!(
            positive.validate_storage_bytes(&[0; 24]),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "array type `f32[2, 3][layout=strided{16,4}]` requires 28 physical storage bytes but \
                               got 24",
        ));
        bytes[12] = 1;
        assert!(matches!(
            positive.validate_storage_bytes(&bytes),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "array layout holes and tile padding must contain zero bytes",
        ));

        // Invalid ranks, potentially aliasing strides, and unrepresentable storage spans fail at construction.
        assert!(matches!(
            ArrayAddressing::new(
                r#type.clone().with_layout(Layout::Strided(StridedLayout::new(vec![4]))),
            ),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "strided layout rank 1 does not match array rank 2",
        ));
        assert!(matches!(
            ArrayAddressing::new(
                r#type.clone().with_layout(Layout::Strided(StridedLayout::new(vec![4, 4]))),
            ),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "strided layout stride 4 on axis 1 is smaller than the 8-byte span \
                occupied by more minor axes and may alias array elements",
        ));
        let overflowing = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(3)]))
            .with_layout(Layout::Strided(StridedLayout::new(vec![isize::MAX])));
        assert!(matches!(
            ArrayAddressing::new(overflowing),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "physical storage span for array type `f32[3][layout=strided{9223372036854775807}]` \
                cannot be represented",
        ));
    }

    #[test]
    fn test_array_tiled_addressing() {
        let matrix_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(3), Dimension::Static(5)]));

        // A minor-to-major permutation without tiles is column-major and introduces no padding, while a descending
        // permutation without tiles reproduces dense row-major storage.
        let permuted = ArrayAddressing::new(
            matrix_type.clone().with_layout(Layout::Tiled(TiledLayout::new(vec![0, 1], Vec::new()))),
        )
        .unwrap();
        assert_eq!(permuted.storage_byte_len(), 60);
        assert_eq!(permuted.byte_range(&[0, 1]), Ok(12..16));
        assert_eq!(permuted.byte_range(&[1, 0]), Ok(4..8));
        assert_eq!(permuted.byte_range(&[2, 4]), Ok(56..60));
        assert_eq!(permuted.byte_range_for_flat_index(5), 4..8);
        assert!(!permuted.is_dense_row_major());

        let row_major = ArrayAddressing::new(
            matrix_type.clone().with_layout(Layout::Tiled(TiledLayout::new(vec![1, 0], Vec::new()))),
        )
        .unwrap();
        assert!(row_major.is_dense_row_major());
        assert_eq!(row_major.byte_range_for_flat_index(5), 20..24);
        assert_eq!(row_major.range(0..15), Ok(ArrayIndexRange { elements: 0..15, bytes: 0..60 }));

        // A 2-by-2 tile pads the physical shape to 4-by-6 and follows XLA's tile-major, then within-tile order.
        let tiled = ArrayAddressing::new(matrix_type.clone().with_layout(Layout::Tiled(TiledLayout::new(
            vec![1, 0],
            vec![Tile::new(vec![TileDimension::Sized(2), TileDimension::Sized(2)])],
        ))))
        .unwrap();
        assert_eq!(tiled.logical_byte_len(), 60);
        assert_eq!(tiled.storage_byte_len(), 96);
        assert!(!tiled.is_dense_row_major());
        assert_eq!(tiled.byte_range(&[0, 0]), Ok(0..4));
        assert_eq!(tiled.byte_range(&[1, 0]), Ok(8..12));
        assert_eq!(tiled.byte_range(&[0, 2]), Ok(16..20));
        assert_eq!(tiled.byte_range(&[2, 3]), Ok(68..72));
        assert_eq!(tiled.byte_range(&[2, 4]), Ok(80..84));
        assert_eq!(tiled.byte_range_for_flat_index(13), 68..72);

        // Tile padding is part of the physical span and must be zero, while the padded logical elements may hold any
        // valid encoding.
        let mut bytes = vec![0; 96];
        bytes[80..84].fill(0xFF);
        assert_eq!(tiled.validate_storage_bytes(&bytes), Ok(()));
        assert_eq!(row_major.validate_storage_bytes(&[0xFF; 60]), Ok(()));
        bytes[84] = 1;
        assert!(matches!(
            tiled.validate_storage_bytes(&bytes),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "array layout holes and tile padding must contain zero bytes",
        ));

        // Repeated tiling may rearrange the within-tile dimensions produced by an earlier tile.
        let nested = ArrayAddressing::new(
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4), Dimension::Static(8)])).with_layout(
                Layout::Tiled(TiledLayout::new(
                    vec![1, 0],
                    vec![
                        Tile::new(vec![TileDimension::Sized(2), TileDimension::Sized(4)]),
                        Tile::new(vec![TileDimension::Sized(2), TileDimension::Sized(1)]),
                    ],
                )),
            ),
        )
        .unwrap();
        assert_eq!(nested.storage_byte_len(), 128);
        assert_eq!(nested.byte_range(&[1, 0]), Ok(4..8));
        assert_eq!(nested.byte_range(&[0, 1]), Ok(8..12));

        // Combined tile dimensions flatten adjacent physical dimensions before ordinary padded tiling is applied.
        let combined = ArrayAddressing::new(
            ArrayType::new(
                DataType::U8,
                Shape::new(vec![
                    Dimension::Static(2),
                    Dimension::Static(7),
                    Dimension::Static(8),
                    Dimension::Static(11),
                    Dimension::Static(10),
                ]),
            )
            .with_layout(Layout::Tiled(TiledLayout::new(
                vec![4, 3, 2, 1, 0],
                vec![Tile::new(vec![
                    TileDimension::Combined,
                    TileDimension::Combined,
                    TileDimension::Sized(2),
                    TileDimension::Combined,
                    TileDimension::Sized(3),
                ])],
            ))),
        )
        .unwrap();
        assert_eq!(combined.logical_byte_len(), 12_320);
        assert_eq!(combined.storage_byte_len(), 12_432);
        assert_eq!(combined.byte_range(&[1, 0, 0, 0, 0]), Ok(6216..6217));

        // Zero-width elements occupy no physical bytes, but the layout must still be well-formed.
        let zero = matrix_type.clone().with_data_type(DataType::Zero);
        let addressing =
            ArrayAddressing::new(zero.clone().with_layout(Layout::Tiled(TiledLayout::new(vec![0, 1], Vec::new()))))
                .unwrap();
        assert!(addressing.is_dense_row_major());
        assert_eq!(addressing.byte_range_for_flat_index(5), 0..0);
        assert!(matches!(
            ArrayAddressing::new(zero.with_layout(Layout::Tiled(TiledLayout::new(vec![0, 0], Vec::new())))),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "tiled layout minor-to-major dimensions must be a permutation of 0..2",
        ));

        // Invalid permutations, tile dimensions, and padded storage spans fail during descriptor construction.
        assert!(matches!(
            ArrayAddressing::new(
                matrix_type.clone().with_layout(Layout::Tiled(TiledLayout::new(vec![0], Vec::new()))),
            ),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "tiled layout rank 1 does not match array rank 2",
        ));
        assert!(matches!(
            ArrayAddressing::new(matrix_type.clone().with_layout(Layout::Tiled(TiledLayout::new(
                vec![1, 0],
                vec![Tile::new(vec![TileDimension::Sized(0)])],
            )))),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "tile 0 dimension 0 must have positive size",
        ));
        assert!(matches!(
            ArrayAddressing::new(matrix_type.clone().with_layout(Layout::Tiled(TiledLayout::new(
                vec![1, 0],
                vec![Tile::new(vec![TileDimension::Combined])],
            )))),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "tile 0 cannot combine its most minor dimension",
        ));
        assert!(matches!(
            ArrayAddressing::new(matrix_type.clone().with_layout(Layout::Tiled(TiledLayout::new(
                vec![1, 0],
                vec![Tile::new(vec![
                    TileDimension::Sized(1),
                    TileDimension::Sized(1),
                    TileDimension::Sized(1),
                ])],
            )))),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "tile 0 has 3 dimensions but the tiled shape has 2",
        ));
        let overflowing = ArrayType::new(DataType::U8, Shape::new(vec![Dimension::Static(usize::MAX)]))
            .with_layout(Layout::Tiled(TiledLayout::new(vec![0], vec![Tile::new(vec![TileDimension::Sized(2)])])));
        assert!(matches!(
            ArrayAddressing::new(overflowing),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == format!(
                    "physical storage span for array type `u8[{}][layout=tiled{{0:T(2)}}]` cannot be represented",
                    usize::MAX,
                ),
        ));
    }

    #[test]
    fn test_array_addressing_data_type_widths() {
        let cases = [
            (DataType::Token, 0),
            (DataType::Zero, 0),
            (DataType::Boolean, 1),
            (DataType::I1, 1),
            (DataType::I2, 1),
            (DataType::I4, 1),
            (DataType::I8, 1),
            (DataType::I16, 2),
            (DataType::I32, 4),
            (DataType::I64, 8),
            (DataType::U1, 1),
            (DataType::U2, 1),
            (DataType::U4, 1),
            (DataType::U8, 1),
            (DataType::U16, 2),
            (DataType::U32, 4),
            (DataType::U64, 8),
            (DataType::F4E2M1FN, 1),
            (DataType::F6E2M3FN, 1),
            (DataType::F6E3M2FN, 1),
            (DataType::F8E3M4, 1),
            (DataType::F8E4M3, 1),
            (DataType::F8E4M3FN, 1),
            (DataType::F8E4M3FNUZ, 1),
            (DataType::F8E4M3B11FNUZ, 1),
            (DataType::F8E5M2, 1),
            (DataType::F8E5M2FNUZ, 1),
            (DataType::F8E5M3FNU, 1),
            (DataType::F8E8M0FNU, 1),
            (DataType::BF16, 2),
            (DataType::F16, 2),
            (DataType::F32, 4),
            (DataType::F64, 8),
            (DataType::C64, 8),
            (DataType::C128, 16),
        ];
        for (data_type, byte_width) in cases {
            let addressing =
                ArrayAddressing::new(ArrayType::new(data_type, Shape::new(vec![Dimension::Static(2)]))).unwrap();
            assert_eq!(addressing.element_byte_width(), byte_width);
            assert_eq!(addressing.logical_byte_len(), 2 * byte_width);
            assert_eq!(addressing.storage_byte_len(), 2 * byte_width);
            assert_eq!(addressing.byte_range_for_flat_index(1), byte_width..2 * byte_width);
            assert_eq!(addressing.validate_storage_bytes(&vec![0; 2 * byte_width]), Ok(()));
        }
    }

    #[test]
    fn test_array_slice_axis() {
        let axis = ArraySliceAxis::new(2, 3, 4);
        assert_eq!(axis.start(), 2);
        assert_eq!(axis.size(), 3);
        assert_eq!(axis.stride(), 4);
        assert_eq!(ArraySliceAxis::from(2..8), ArraySliceAxis::new(2, 6, 1));
        assert_eq!(ArraySliceAxis::from(8..2), ArraySliceAxis::new(8, 0, 1));
    }

    #[test]
    fn test_array_slice_axis_serialization() {
        for (axis, json) in [
            (ArraySliceAxis::new(0, 4, 1), r#"{"start":0,"size":4,"stride":1}"#),
            (ArraySliceAxis::new(2, 3, 5), r#"{"start":2,"size":3,"stride":5}"#),
        ] {
            let encoded = serde_json::to_string(&axis).unwrap();
            assert_eq!(encoded, json);
            assert_eq!(serde_json::from_str::<ArraySliceAxis>(&encoded).unwrap(), axis);
        }
        assert!(serde_json::from_str::<ArraySliceAxis>(r#"{"start":0,"size":1,"stride":1,"extra":0}"#).is_err());
    }

    #[test]
    fn test_array_index_ranges() {
        let addressing = ArrayAddressing::new(ArrayType::new(
            DataType::F32,
            Shape::new(vec![Dimension::Static(3), Dimension::Static(4)]),
        ))
        .unwrap();

        // A complete selection coalesces into one range, while a partial innermost dimension emits one range per row.
        let axes: [ArraySliceAxis; 2] = [(0..3).into(), (0..4).into()];
        let ranges = addressing.ranges(&axes).unwrap();
        assert_eq!(ranges.element_count(), 12);
        assert_eq!(ranges.collect::<Vec<_>>(), vec![ArrayIndexRange { elements: 0..12, bytes: 0..48 }],);
        assert_eq!(
            addressing
                .ranges(&[ArraySliceAxis::new(0, 3, 1), ArraySliceAxis::new(1, 2, 1)])
                .unwrap()
                .collect::<Vec<_>>(),
            vec![
                ArrayIndexRange { elements: 1..3, bytes: 4..12 },
                ArrayIndexRange { elements: 5..7, bytes: 20..28 },
                ArrayIndexRange { elements: 9..11, bytes: 36..44 },
            ],
        );

        // A strided outer dimension retains contiguous rows; a strided inner dimension emits individual elements.
        assert_eq!(
            addressing
                .ranges(&[ArraySliceAxis::new(0, 2, 2), ArraySliceAxis::new(0, 4, 1)])
                .unwrap()
                .collect::<Vec<_>>(),
            vec![ArrayIndexRange { elements: 0..4, bytes: 0..16 }, ArrayIndexRange { elements: 8..12, bytes: 32..48 },],
        );
        assert_eq!(
            addressing
                .ranges(&[ArraySliceAxis::new(0, 2, 1), ArraySliceAxis::new(0, 2, 2)])
                .unwrap()
                .collect::<Vec<_>>(),
            vec![
                ArrayIndexRange { elements: 0..1, bytes: 0..4 },
                ArrayIndexRange { elements: 2..3, bytes: 8..12 },
                ArrayIndexRange { elements: 4..5, bytes: 16..20 },
                ArrayIndexRange { elements: 6..7, bytes: 24..28 },
            ],
        );

        // A partial axis joins the complete ones after it. The upper bound counts the remaining blocks.
        let nested = ArrayAddressing::new(ArrayType::new_static(DataType::U8, [2, 3, 2, 2])).unwrap();
        let axes = [(0..2).into(), (1..3).into(), (0..2).into(), (0..2).into()];
        let mut ranges = nested.ranges(&axes).unwrap();
        assert_eq!(ranges.size_hint(), (1, Some(2)));
        assert_eq!(ranges.next(), Some(ArrayIndexRange { elements: 4..12, bytes: 4..12 }));
        assert_eq!(ranges.next(), Some(ArrayIndexRange { elements: 16..24, bytes: 16..24 }));
        assert_eq!(ranges.next(), None);

        // The stride of a singleton axis cannot split a contiguous block.
        let singleton = ArrayAddressing::new(ArrayType::new_static(DataType::U16, [2, 1, 4])).unwrap();
        let axes = [(0..2).into(), ArraySliceAxis::new(0, 1, 3), (0..4).into()];
        let ranges = singleton.ranges(&axes).unwrap();
        assert_eq!(ranges.size_hint(), (1, Some(1)));
        assert_eq!(ranges.collect::<Vec<_>>(), vec![ArrayIndexRange { elements: 0..8, bytes: 0..16 }]);

        // Coalescing follows physical storage and therefore splits permuted and reversed layouts.
        let permuted = ArrayAddressing::new(
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(2), Dimension::Static(3)]))
                .with_layout(Layout::Tiled(TiledLayout::new(vec![0, 1], Vec::new()))),
        )
        .unwrap();
        assert_eq!(
            permuted.ranges(&[(0..2).into(), (0..3).into()]).unwrap().collect::<Vec<_>>(),
            vec![
                ArrayIndexRange { elements: 0..1, bytes: 0..4 },
                ArrayIndexRange { elements: 1..2, bytes: 8..12 },
                ArrayIndexRange { elements: 2..3, bytes: 16..20 },
                ArrayIndexRange { elements: 3..4, bytes: 4..8 },
                ArrayIndexRange { elements: 4..5, bytes: 12..16 },
                ArrayIndexRange { elements: 5..6, bytes: 20..24 },
            ],
        );
        let reversed = ArrayAddressing::new(
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(3)]))
                .with_layout(Layout::Strided(StridedLayout::new(vec![-4]))),
        )
        .unwrap();
        assert_eq!(
            reversed.ranges(&[(0..3).into()]).unwrap().collect::<Vec<_>>(),
            vec![
                ArrayIndexRange { elements: 0..1, bytes: 8..12 },
                ArrayIndexRange { elements: 1..2, bytes: 4..8 },
                ArrayIndexRange { elements: 2..3, bytes: 0..4 },
            ],
        );

        // Rank-zero selections contain one element, while any zero selection size yields no ranges.
        let scalar = ArrayAddressing::new(ArrayType::scalar(DataType::F32)).unwrap();
        assert_eq!(
            scalar.ranges(&[]).unwrap().collect::<Vec<_>>(),
            vec![ArrayIndexRange { elements: 0..1, bytes: 0..4 }],
        );
        assert_eq!(
            addressing
                .ranges(&[ArraySliceAxis::new(3, 0, 1), ArraySliceAxis::new(0, 4, 1)])
                .unwrap()
                .collect::<Vec<_>>(),
            Vec::<ArrayIndexRange>::new(),
        );

        // Invalid selection metadata is rejected completely before iteration begins.
        assert!(matches!(
            addressing.ranges(&[ArraySliceAxis::new(0, 1, 1)]),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "array selection for rank 2 requires 2 slice axes but got 1",
        ));
        assert!(matches!(
            addressing.ranges(&[ArraySliceAxis::new(0, 1, 1), ArraySliceAxis::new(0, 1, 0)]),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "array selection stride must be positive on axis 1",
        ));
        assert!(matches!(
            addressing.ranges(&[ArraySliceAxis::new(0, 1, 1), ArraySliceAxis::new(3, 2, 1)]),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "array selection reaches index 4 on axis 1, past dimension size 4",
        ));
        let zero_width =
            ArrayAddressing::new(ArrayType::new(DataType::Zero, Shape::new(vec![Dimension::Static(usize::MAX)])))
                .unwrap();
        assert!(matches!(
            zero_width.ranges(&[ArraySliceAxis::new(0, usize::MAX, 2)]),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "array selection index calculation overflowed on axis 0",
        ));
    }

    #[test]
    fn test_array_addressing_logical_element_ranges() {
        let scalar = ArrayAddressing::new(ArrayType::scalar(DataType::F32)).unwrap();
        assert_eq!(scalar.logical_element_ranges(&[]).unwrap().collect::<Vec<_>>(), vec![0..1]);
        assert!(matches!(
            scalar.logical_element_ranges(&[ArraySliceAxis::new(0, 1, 1)]),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "array selection for rank 0 requires 0 slice axes but got 1",
        ));

        let empty_array = ArrayAddressing::new(ArrayType::new_static(DataType::F32, [0, 3])).unwrap();
        assert_eq!(
            empty_array
                .logical_element_ranges(&[ArraySliceAxis::new(0, 0, 1), ArraySliceAxis::new(0, 3, 1)])
                .unwrap()
                .collect::<Vec<_>>(),
            vec![],
        );

        let contiguous = ArrayAddressing::new(ArrayType::new_static(DataType::F32, [3, 4])).unwrap();
        assert_eq!(
            contiguous
                .logical_element_ranges(&[ArraySliceAxis::new(3, 0, 1), ArraySliceAxis::new(1, 2, 1)])
                .unwrap()
                .collect::<Vec<_>>(),
            vec![],
        );
        assert!(matches!(
            contiguous.logical_element_ranges(&[ArraySliceAxis::new(4, 0, 1), ArraySliceAxis::new(0, 4, 1)]),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "empty array selection starts at 4 on axis 0, past dimension size 3",
        ));
        assert!(matches!(
            contiguous.logical_element_ranges(&[ArraySliceAxis::new(0, 1, 0), ArraySliceAxis::new(0, 4, 1)]),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "array selection stride must be positive on axis 0",
        ));
    }

    #[test]
    fn test_array_addressing_logical_element_ranges_layouts() {
        let contiguous = ArrayAddressing::new(ArrayType::new_static(DataType::F32, [3, 4])).unwrap();
        let strided = ArrayAddressing::new(
            ArrayType::new_static(DataType::F32, [3, 4])
                .with_layout(Layout::Strided(StridedLayout::new(vec![-32, -8]))),
        )
        .unwrap();
        let tiled = ArrayAddressing::new(ArrayType::new_static(DataType::F32, [3, 4]).with_layout(Layout::Tiled(
            TiledLayout::new(vec![0, 1], vec![Tile::new(vec![TileDimension::Sized(2), TileDimension::Sized(2)])]),
        )))
        .unwrap();
        let whole_axes = [ArraySliceAxis::new(0, 3, 1), ArraySliceAxis::new(0, 4, 1)];
        assert_eq!(strided.ranges(&whole_axes).unwrap().count(), 12);
        for addressing in [&contiguous, &strided, &tiled] {
            assert_eq!(addressing.logical_element_ranges(&whole_axes).unwrap().collect::<Vec<_>>(), vec![0..12]);
            assert_eq!(
                addressing
                    .logical_element_ranges(&[ArraySliceAxis::new(1, 2, 1), ArraySliceAxis::new(0, 4, 1)])
                    .unwrap()
                    .collect::<Vec<_>>(),
                vec![4..12],
            );
            assert_eq!(
                addressing
                    .logical_element_ranges(&[ArraySliceAxis::new(1, 1, 2), ArraySliceAxis::new(1, 2, 1)])
                    .unwrap()
                    .collect::<Vec<_>>(),
                vec![5..7],
            );
            assert_eq!(
                addressing
                    .logical_element_ranges(&[ArraySliceAxis::new(0, 2, 1), ArraySliceAxis::new(1, 2, 1)])
                    .unwrap()
                    .collect::<Vec<_>>(),
                vec![1..3, 5..7],
            );
            assert_eq!(
                addressing
                    .logical_element_ranges(&[ArraySliceAxis::new(0, 2, 2), ArraySliceAxis::new(0, 4, 1)])
                    .unwrap()
                    .collect::<Vec<_>>(),
                vec![0..4, 8..12],
            );
            assert_eq!(
                addressing
                    .logical_element_ranges(&[ArraySliceAxis::new(0, 2, 2), ArraySliceAxis::new(1, 2, 2)])
                    .unwrap()
                    .collect::<Vec<_>>(),
                vec![1..2, 3..4, 9..10, 11..12],
            );
        }
    }

    #[test]
    fn test_array_addressing_logical_element_ranges_strided_selections() {
        // Logical offsets must match the default layout even when physical storage has gaps, reverses axes,
        // or tiles columns. Include empty selections and strides that skip across rows.
        let contiguous = ArrayAddressing::new(ArrayType::new_static(DataType::I8, [2, 3, 2])).unwrap();
        let strided = ArrayAddressing::new(
            ArrayType::new_static(DataType::I8, [2, 3, 2])
                .with_layout(Layout::Strided(StridedLayout::new(vec![-32, -8, -2]))),
        )
        .unwrap();
        let tiled = ArrayAddressing::new(ArrayType::new_static(DataType::I8, [2, 3, 2]).with_layout(Layout::Tiled(
            TiledLayout::new(vec![0, 1, 2], vec![Tile::new(vec![TileDimension::Sized(2), TileDimension::Sized(2)])]),
        )))
        .unwrap();
        let extent_2_axes = [
            ArraySliceAxis::new(0, 0, 1),
            ArraySliceAxis::new(2, 0, 1),
            ArraySliceAxis::new(0, 1, 1),
            ArraySliceAxis::new(0, 1, 2),
            ArraySliceAxis::new(1, 1, 2),
            ArraySliceAxis::new(0, 2, 1),
        ];
        let extent_3_axes = [
            ArraySliceAxis::new(0, 0, 1),
            ArraySliceAxis::new(3, 0, 1),
            ArraySliceAxis::new(0, 1, 2),
            ArraySliceAxis::new(1, 1, 1),
            ArraySliceAxis::new(2, 1, 1),
            ArraySliceAxis::new(0, 2, 1),
            ArraySliceAxis::new(1, 2, 1),
            ArraySliceAxis::new(0, 2, 2),
            ArraySliceAxis::new(0, 3, 1),
        ];
        for axis_0 in extent_2_axes {
            for axis_1 in extent_3_axes {
                for axis_2 in extent_2_axes {
                    let axes = [axis_0, axis_1, axis_2];
                    let expected = contiguous.ranges(&axes).unwrap().map(|range| range.elements()).collect::<Vec<_>>();
                    for addressing in [&contiguous, &strided, &tiled] {
                        assert_eq!(addressing.logical_element_ranges(&axes).unwrap().collect::<Vec<_>>(), expected);
                    }
                }
            }
        }
    }

    #[test]
    fn test_array_addressing_display_storage() -> Result<(), ProgramError> {
        let r#type = ArrayType::new_static(DataType::Boolean, [2, 2])
            .with_layout(Layout::Strided(StridedLayout::new(vec![1, 2])));
        let addressing = ArrayAddressing::new(r#type)?;
        assert_eq!(addressing.display_storage(&[0, 0, 1, 1])?.to_string(), "[[false, true], [false, true]]");
        assert!(matches!(
            addressing.display_storage(&[0, 0, 2, 1]),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "array element 1 has invalid `bool` byte encoding [2]",
        ));
        Ok(())
    }

    #[test]
    fn test_array_addressing_display_storage_unchecked() -> Result<(), ProgramError> {
        // Integral floats keep their decimal point, and the types without storage render one word per element.
        let floats = ArrayAddressing::new(ArrayType::new_static(DataType::F32, [2]))?;
        let bytes = [1.0f32, 2.5].map(f32::to_ne_bytes).concat();
        assert_eq!(floats.display_storage_unchecked(&bytes).to_string(), "[1.0, 2.5]");
        let zeros = ArrayAddressing::new(ArrayType::new_static(DataType::Zero, [2]))?;
        assert_eq!(zeros.display_storage_unchecked(&[]).to_string(), "[zero, zero]");
        let scalar = ArrayAddressing::new(ArrayType::scalar(DataType::I8))?;
        assert_eq!(scalar.display_storage_unchecked(&[0xff]).to_string(), "-1");
        Ok(())
    }

    #[test]
    fn test_array_addressing_fmt_elements() -> Result<(), ProgramError> {
        let addressing = ArrayAddressing::new(ArrayType::new_static(DataType::F32, [2, 2]))?;
        let mut output = String::new();
        let result = addressing.fmt_elements(&mut output, |output, index| {
            if index == 2 {
                return Err(std::fmt::Error);
            }
            write!(output, "{index}")
        });
        assert_eq!(result, Err(std::fmt::Error));
        assert_eq!(output, "[[0, 1], [");
        Ok(())
    }
}
