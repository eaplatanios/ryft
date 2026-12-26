//! Tile traversal and image window helpers for kernel bodies.
//!
//! [`planar_snake`] maps a linear work index to a pair of tile indices, so that consecutive programs visit neighboring
//! tiles. [`Im2Col`] reads the channels of a pixel from an overlapping image window. Both stage portable operations,
//! which every kernel compiler and the host interpreter can check in the same way as handwritten indexing.

use ryft_core::{
    Add, And, Array, ArrayIrType, ArrayIrValue, Axis, Compare, ConvertElementType, DataType, DimensionBounds,
    DimensionFromScalarOperation, DimensionToScalar, DimensionType, DimensionValue, Div, MAX_DIMENSION_EXTENT, Maximum,
    Minimum, Mul, NamedAxes, ProgramError, ReferenceMemberType, Rem, Reshape, SaturatingSub, Select, StagingContext,
    Sub, Tracer, Type, TypeError, Typed, Zero,
};

use crate::authoring::KernelContextExtension;
use crate::indexing::TileLoadOperation;
use crate::mappings::BoundaryPolicy;
use crate::operations::{KernelExtension, KernelOperation};

/// Maps a linear work index to a pair of `U32` tile indices in a rectangular grid of the given `shape`.
///
/// The traversal splits `minor_axis` into strips of up to `tile_width` elements. Within each strip, the minor
/// coordinate varies fastest. The other coordinate reverses direction from one strip to the next, keeping consecutive
/// tiles close at strip boundaries. For example, `shape = [5, 3]`, `minor_axis = 0` and `tile_width = 2` visit each
/// tile at the following linear index:
///
/// ```text
///   0   2   4
///   1   3   5
///  10   8   6
///  11   9   7
///  12  13  14
/// ```
///
/// Pass a grid coordinate whose bounds fit the traversal or a scalar `U32` array whose value is less than
/// `shape[0] * shape[1]`. The result is always in array axis order. Use it as the block indices of a [tile
/// load](KernelContextExtension::tile_load).
///
/// # Errors
///
/// Returns a [`ProgramError`] for an invalid axis, a zero extent or width, a grid size exceeding `u32::MAX`,
/// an incompatible index type, or a failure to stage the indexing arithmetic.
pub fn planar_snake<C, Extension>(
    index: &Tracer<C>,
    shape: [usize; 2],
    minor_axis: impl Into<Axis>,
    tile_width: usize,
) -> Result<[Tracer<C>; 2], ProgramError>
where
    C: NamedAxes
        + StagingContext<Type = ArrayIrType, Constant = ArrayIrValue<Array>, Operation = KernelOperation<Extension>>,
    Extension: KernelExtension,
{
    let axis = minor_axis.into().normalize(2)?;
    let Some(size) = shape[0].checked_mul(shape[1]).filter(|&size| size > 0 && u32::try_from(size).is_ok()) else {
        return Err(TypeError::invalid("a planar snake grid must contain between 1 and `u32::MAX` tiles").into());
    };

    if tile_width == 0 {
        return Err(TypeError::invalid("a planar snake tile width must be positive").into());
    }

    let context = index.context();
    let index = match index.r#type().as_ref() {
        ArrayIrType::Dimension(dimension) if dimension.maximum_extent().is_some_and(|maximum| maximum < size) => {
            index.to_scalar()?.convert_element_type(DataType::U32)?
        }
        ArrayIrType::Array(array) if array.rank() == 0 && array.data_type() == DataType::U32 => index.clone(),
        _ => {
            return Err(TypeError::invalid(
                "a planar snake index must be a dimension bounded by the grid or a scalar `u32` array",
            )
            .into());
        }
    };

    let scalar = |value| context.scalar::<u32>(value);
    let split = |offset: &Tracer<C>, width| -> Result<_, ProgramError> {
        let width = scalar(width)?;
        let quotient = offset.div(&width)?;
        let remainder = offset.sub(&quotient.mul(&width)?)?;
        Ok((quotient, remainder))
    };

    let minor_extent = shape[axis];
    let major_extent = shape[1 - axis];
    let (major, minor) = if tile_width >= minor_extent {
        split(&index, minor_extent)?
    } else {
        let (strip, offset) = split(&index, major_extent * tile_width)?;
        let (mut major, mut minor) = split(&offset, tile_width)?;

        // Keep each divisor a positive constant so that the GPU compiler emits plain unsigned division without a guard.
        let tail = minor_extent % tile_width;
        if tail != 0 {
            let last = strip.equal(&scalar(minor_extent / tile_width)?)?;
            let (last_major, last_minor) = split(&offset, tail)?;
            major = last.select(&last_major, &major)?;
            minor = last.select(&last_minor, &minor)?;
        }

        let one = scalar(1)?;
        let odd = strip.and(&one)?.equal(&one)?;
        let reverse = scalar(major_extent - 1)?.sub(&major)?;
        let start = strip.mul(&scalar(tile_width)?)?;
        (odd.select(&reverse, &major)?, start.add(&minor)?)
    };

    Ok(if axis == 0 { [minor, major] } else { [major, minor] })
}

/// A read-only view of overlapping windows of a channels-last image reference. The first axis of the view enumerates
/// the windows in row-major order, starting with the batch axis. Each window has one axis per spatial dimension
/// followed by the channels. With two spatial dimensions the indexing is:
///
/// ```text
/// row = (batch * output_height + y) * output_width + x
/// view[row, dy, dx, c] = padded[batch, y + dy, x + dx, c]
/// ```
///
/// Use a grid coordinate or loop index to select the row for each [load](Self::load). The view stages a
/// [masked tile load](TileLoadOperation) for the selected channels. Only those channels need storage.
pub struct Im2Col<'o, C: StagingContext, const N: usize> {
    /// Image reference of static shape `[batch, spatial..., channels]`, without the padding.
    source: &'o Tracer<C>,

    /// Window extent along each spatial axis, in pixels. Each extent is positive and fits the padded axis.
    window: [usize; N],

    /// Number of zeros before the first pixel along each spatial axis. The padding after the last pixel only affects
    /// the number of positions, because loads beyond the source already read as zeros.
    lower: [usize; N],

    /// Number of window positions along each spatial axis of the padded image, with unit strides.
    positions: [usize; N],

    /// Number of windows over all images, which is the batch size times the product of the positions. Loads clamp
    /// larger row indices to this value, which selects an entirely masked window.
    rows: usize,
}

impl<'o, C, Extension, const N: usize> Im2Col<'o, C, N>
where
    C: NamedAxes
        + StagingContext<Type = ArrayIrType, Constant = ArrayIrValue<Array>, Operation = KernelOperation<Extension>>,
    Extension: KernelExtension,
{
    /// Views a reference of shape `[batch, spatial..., channels]` as windows with unit strides. Each pair in `padding`
    /// gives the number of zeros before and after the corresponding spatial axis. An axis of length `s` with padding
    /// `(lo, hi)` and window size `k` contributes `s + lo + hi - k + 1` positions per image.
    ///
    /// # Errors
    ///
    /// Requires a static source with one to three spatial axes and a byte-sized or wider element type that represents
    /// zero. Rejects an empty or oversized window and dimensions that cannot represent the padded coordinates, row
    /// count or first masked position.
    pub fn new(source: &'o Tracer<C>, window: [usize; N], padding: [(usize, usize); N]) -> Result<Self, ProgramError> {
        let r#type = source.r#type();

        let Some(input) = r#type.referent().filter(|input| (1..=3).contains(&N) && input.rank() == N + 2) else {
            return Err(TypeError::invalid("im2col requires a reference with one to three spatial axes").into());
        };

        let Some(shape) = input.static_dimensions() else {
            return Err(TypeError::invalid("im2col requires a static input shape").into());
        };

        if input.data_type().bit_width() < 8 {
            return Err(TypeError::invalid("im2col requires at least one byte per element").into());
        }

        input.validate_zero()?;

        let mut positions = [0; N];
        let mut rows = shape[0];
        for axis in 0..N {
            let (lo, hi) = padding[axis];

            let padded = shape[axis + 1].checked_add(lo).and_then(|s| s.checked_add(hi));
            let Some(padded) = padded.filter(|&s| s < MAX_DIMENSION_EXTENT) else {
                return Err(TypeError::invalid("a padded im2col axis exceeds the dimension range").into());
            };

            if window[axis] == 0 || window[axis] > padded {
                return Err(TypeError::invalid(format!("the im2col window must fit padded axis {axis}")).into());
            }

            positions[axis] = padded - window[axis] + 1;
            rows = rows
                .checked_mul(positions[axis])
                .filter(|&n| n < MAX_DIMENSION_EXTENT)
                .ok_or_else(|| TypeError::invalid("the im2col row count exceeds the dimension range"))?;
        }

        Ok(Self { source, window, lower: padding.map(|(lo, _)| lo), positions, rows })
    }

    /// Reads `width` consecutive channels starting at `channel` from the pixel at `offsets` within window `row`. The
    /// result is a vector. Padding, rows beyond the last window and channels beyond the last input channel read as
    /// zeros.
    ///
    /// # Errors
    ///
    /// Requires a positive width and indices that are dimensions or scalar integer arrays in the same trace as the
    /// source. At execution, each index must fit a non-negative dimension. Each offset must also be strictly smaller
    /// than its window size.
    pub fn load(
        &self,
        row: &Tracer<C>,
        offsets: [&Tracer<C>; N],
        channel: &Tracer<C>,
        width: usize,
    ) -> Result<Tracer<C>, ProgramError> {
        let r#type = self.source.r#type();
        let input = r#type.referent().unwrap();
        let channels = input.dimension(N + 1).value().unwrap();
        if width == 0 || channels.checked_add(width).is_none_or(|end| end > MAX_DIMENSION_EXTENT) {
            return Err(TypeError::invalid("im2col requires a positive channel width that fits a dimension").into());
        }

        let context = self.source.context();
        let index = |value: &Tracer<C>, name, limit: Option<usize>| -> Result<_, ProgramError> {
            let scalar = if let ArrayIrType::Dimension(dimension) = value.r#type().as_ref() {
                if limit.is_none_or(|end| dimension.maximum_extent().is_some_and(|max| max < end)) {
                    return Ok(value.clone());
                }
                value.to_scalar()?
            } else {
                value.clone()
            };
            let output = DimensionType::new(name, DimensionBounds::non_negative(limit)?);
            let operation = DimensionFromScalarOperation::new(output)
                .with_input_types(std::slice::from_ref(scalar.r#type().as_ref()))?;
            Ok(context.bind(operation, vec![], &[scalar])?.remove(0))
        };

        // Clamp entirely masked rows and channels to the first position beyond the image. This keeps the exclusive end
        // of the read representable even for the largest index.
        let dimension = |size| context.lift(ArrayIrValue::Dimension(DimensionValue::constant(size)?));
        let mut row = index(row, "row", None)?.minimum(&dimension(self.rows)?)?;
        let channel = index(channel, "channel", None)?.minimum(&dimension(channels)?)?;

        // Successive remainders give the spatial coordinates, leaving the batch index in `row`.
        let mut inputs = Vec::with_capacity(N + 4);
        inputs.push(self.source.clone());
        for axis in (0..N).rev() {
            let count = dimension(self.positions[axis])?;
            let offset = index(offsets[axis], "offset", Some(self.window[axis]))?;
            let pixel = row.rem(&count)?.add(&offset)?;
            row = row.div(&count)?;

            // A negative input coordinate cannot be a dimension. Send it to the first masked pixel instead. The upper
            // padding already falls outside the input.
            let start = if self.lower[axis] == 0 {
                pixel
            } else {
                let lo = dimension(self.lower[axis])?;
                let before = lo.saturating_sub(&pixel)?.minimum(&dimension(1)?)?;
                let end = dimension(input.dimension(axis + 1).value().unwrap())?;
                pixel.saturating_sub(&lo)?.maximum(&before.mul(&end)?)?
            };
            inputs.push(start);
        }

        inputs.push(row);
        inputs[1..].reverse();
        inputs.push(channel);
        inputs.push(context.zero(&input.scalar_like()?.into())?);

        // The channel start counts elements, so a read may straddle two channel tiles.
        let mut shape = vec![1; N + 1];
        shape.push(width);
        let types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
        let load = TileLoadOperation::new(shape, BoundaryPolicy::Masked)?.with_input_types(&types)?;

        context.bind(load, vec![], &inputs)?.remove(0).reshape([width])
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{
        ArrayType, AxisError, DimensionFromScalar, DimensionVariable, ReferenceRead, ReferenceType, ReferenceWrite,
    };

    use crate::authoring::tests::TestContext;
    use crate::calls::{KernelCallOperation, KernelDefinition};

    use super::*;

    #[test]
    fn test_planar_snake() {
        // Read row-major tile numbers in traversal order. Zero is reserved for an out-of-bounds load.
        for (shape, axis, width, scalar, expected) in [
            // The final partial strip runs forward in the first grid and backward in the second.
            ([5, 3], 0, 2, false, vec![1u32, 4, 2, 5, 3, 6, 9, 12, 8, 11, 7, 10, 13, 14, 15]),
            ([3, 5], -1, 3, false, vec![1, 2, 3, 6, 7, 8, 11, 12, 13, 14, 15, 9, 10, 4, 5]),
            ([2, 4], 1, 2, true, vec![1, 2, 5, 6, 7, 8, 3, 4]),
            ([2, 3], 1, usize::MAX, false, vec![1, 2, 3, 4, 5, 6]),
        ] {
            let size = expected.len();
            let operation = KernelCallOperation::from_tiled_output(
                &[ArrayType::new_static(DataType::U32, shape)],
                ArrayType::new_static(DataType::U32, [size]),
                1,
                vec![1],
                BoundaryPolicy::InBounds,
            )
            .unwrap();

            let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, coordinates)| {
                let index = if scalar {
                    coordinates[0].to_scalar()?.convert_element_type(DataType::U32)?
                } else {
                    coordinates[0].clone()
                };
                let indices = planar_snake(&index, shape, axis, width)?;
                let value = references[0].context().tile_load(&references[0], [1, 1], &indices, Some(0u32))?;
                references[1].write(&value.reshape([1])?)
            })
            .unwrap();

            let definition = KernelDefinition::from_source(definition.to_source().unwrap()).unwrap();
            let input = Array::vector((1..=size as u32).collect()).unwrap().reshape(shape).unwrap();
            assert_eq!(definition.interpret(vec![input], size), Ok(vec![Array::vector(expected).unwrap()]));
        }
    }

    #[test]
    fn test_planar_snake_invalid_arguments() {
        let context = TestContext::new();
        let index = context.input(ArrayType::scalar(DataType::U32).into());

        // Reject empty grids and both host and device overflow before staging any arithmetic.
        for shape in [[0, 3], [usize::MAX, 2], [u32::MAX as usize, 2]] {
            assert_eq!(
                planar_snake(&index, shape, 0, 1).unwrap_err(),
                ProgramError::Type(TypeError::invalid(
                    "a planar snake grid must contain between 1 and `u32::MAX` tiles",
                )),
            );
        }

        assert_eq!(
            planar_snake(&index, [2, 3], 2, 1).unwrap_err(),
            ProgramError::Axis(AxisError::OutOfBounds { axis: 2.into(), rank: 2 }),
        );
        assert_eq!(
            planar_snake(&index, [2, 3], 0, 0).unwrap_err(),
            ProgramError::Type(TypeError::invalid("a planar snake tile width must be positive")),
        );

        // A grid coordinate must be provably in range. A scalar work index must already be unsigned.
        let coordinate = DimensionType::new("index", DimensionBounds::non_negative(Some(7)).unwrap());
        for index_type in [
            coordinate.into(),
            ArrayType::scalar(DataType::I32).into(),
            ArrayType::new_static(DataType::U32, [1]).into(),
        ] {
            let index = context.input(index_type);
            assert_eq!(
                planar_snake(&index, [2, 3], 0, 1).unwrap_err(),
                ProgramError::Type(TypeError::invalid(
                    "a planar snake index must be a dimension bounded by the grid or a scalar `u32` array",
                )),
            );
        }
    }

    #[test]
    fn test_im2_col_new() {
        let context = TestContext::new();
        let input = context.input(ReferenceType::new(ArrayType::new_static(DataType::F32, [2, 3, 4])).into());
        let view = Im2Col::new(&input, [2], [(1, 2)]).unwrap();
        assert_eq!(view.positions, [5]);
        assert_eq!(view.rows, 10);

        assert_eq!(
            Im2Col::new(&input, [1, 1], [(0, 0); 2]).err(),
            Some(ProgramError::Type(TypeError::invalid("im2col requires a reference with one to three spatial axes"))),
        );
        for size in [0, 4] {
            assert_eq!(
                Im2Col::new(&input, [size], [(0, 0)]).err(),
                Some(ProgramError::Type(TypeError::invalid("the im2col window must fit padded axis 0"))),
            );
        }
        assert_eq!(
            Im2Col::new(&input, [1], [(usize::MAX, 0)]).err(),
            Some(ProgramError::Type(TypeError::invalid("a padded im2col axis exceeds the dimension range"))),
        );
        assert_eq!(
            Im2Col::new(&input, [1], [(0, MAX_DIMENSION_EXTENT / 2)]).err(),
            Some(ProgramError::Type(TypeError::invalid("the im2col row count exceeds the dimension range"))),
        );

        let packed = context.input(ReferenceType::new(ArrayType::new_static(DataType::U4, [1, 3, 4])).into());
        assert_eq!(
            Im2Col::new(&packed, [1], [(0, 0)]).err(),
            Some(ProgramError::Type(TypeError::invalid("im2col requires at least one byte per element"))),
        );
    }

    #[test]
    fn test_im2_col_load() {
        let shape = [2, 2, 2, 3];
        let operation = KernelCallOperation::from_tiled_output(
            &[ArrayType::new_static(DataType::U32, shape), ArrayType::scalar(DataType::U32)],
            ArrayType::new_static(DataType::U32, [9, 3]),
            2,
            vec![1, 3],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, coordinates)| {
            let image = Im2Col::new(&references[0], [2, 2], [(1, 0), (0, 1)])?;
            let offset = references[1].read()?;
            let channel = references[0].context().scalar::<u32>(1)?;
            let pixel = image.load(&coordinates[0], [&offset, &offset], &channel, 3)?;
            references[2].write(&pixel.reshape([1, 3])?)
        })
        .unwrap();

        // The top left corner of each window sees the top padding. The bottom right corner sees the right padding. Both
        // read past the last channel, then past the last window of the second image.
        let definition = KernelDefinition::from_source(definition.to_source().unwrap()).unwrap();
        let input = Array::vector((1..=24u32).collect()).unwrap().reshape(shape).unwrap();
        let pad = [0u32; 3];
        for (offset, rows) in [
            (0u32, [pad, pad, [2, 3, 0], [5, 6, 0], pad, pad, [14, 15, 0], [17, 18, 0], pad]),
            (1, [[5, 6, 0], pad, [11, 12, 0], pad, [17, 18, 0], pad, [23, 24, 0], pad, pad]),
        ] {
            let expected = Array::matrix(9, 3, rows.as_flattened().to_vec()).unwrap();
            let values = vec![input.clone(), Array::scalar(offset).unwrap()];
            assert_eq!(definition.interpret(values, 9), Ok(vec![expected]));
        }

        let offset = Array::scalar(2u32).unwrap();
        let limit = DimensionVariable::new("offset", DimensionBounds::non_negative(Some(2)).unwrap());
        let error = offset.to_dimension(limit).unwrap_err();
        assert_eq!(definition.interpret(vec![input, offset], 9), Err(error));
    }

    #[test]
    fn test_im2_col_load_volume() {
        let shape = [1, 2, 2, 3, 1];
        let operation = KernelCallOperation::from_tiled_output(
            &[ArrayType::new_static(DataType::U32, shape)],
            ArrayType::new_static(DataType::U32, [4, 1]),
            1,
            vec![1, 1],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, coordinates)| {
            let volume = Im2Col::new(&references[0], [2, 1, 2], [(0, 0); 3])?;
            let one = references[0].context().scalar::<u32>(1)?;
            let zero = &coordinates[1];
            let pixel = volume.load(&coordinates[0], [&one, zero, &one], zero, 1)?;
            references[1].write(&pixel.reshape([1, 1])?)
        })
        .unwrap();

        // Each window reads its second plane, skipping the first column of each input row.
        let input = Array::vector((1..=12u32).collect()).unwrap().reshape(shape).unwrap();
        let expected = Array::matrix(4, 1, vec![8u32, 9, 11, 12]).unwrap();
        assert_eq!(definition.interpret(vec![input], 4), Ok(vec![expected]));
    }

    #[test]
    fn test_im2_col_load_invalid_width() {
        let context = TestContext::new();
        let input = context.input(ReferenceType::new(ArrayType::new_static(DataType::F32, [1, 3, 4])).into());
        let image = Im2Col::new(&input, [2], [(0, 0)]).unwrap();
        let zero = context.scalar::<u32>(0).unwrap();
        for width in [0, MAX_DIMENSION_EXTENT, usize::MAX] {
            assert_eq!(
                image.load(&zero, [&zero], &zero, width).unwrap_err(),
                ProgramError::Type(TypeError::invalid(
                    "im2col requires a positive channel width that fits a dimension"
                )),
            );
        }
    }
}
