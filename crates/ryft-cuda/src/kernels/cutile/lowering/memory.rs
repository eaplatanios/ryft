//! Addressing, clipping and masking of global parameter windows in Tile IR.
//!
//! [Reference transforms](ryft_core::ArrayReferenceTransform) keep each surviving axis relative to its enclosing
//! window. Tile offsets move the origin within that view. Window masks account for padding and projected coordinates
//! before the address calculation checks the runtime extents of the original parameter.

use std::ops::Range;

use cutile_ir::ir::{PointerAttribute, ScalarType, Signedness};

use ryft_core::{
    ArrayIrOperation, ArrayIrType, ArrayReferenceTransform, ArrayReferenceTransformIndex, AtomId, ComparisonDirection,
    DataType, DimensionOperation, Typed,
};
use ryft_kernels::{KERNEL_CALL_OPERATION_NAME, KernelOperation};

use crate::kernels::cutile::Error;
use crate::kernels::cutile::intrinsics::CuTileExtension;
use crate::kernels::cutile::tiles::{Value as TileValue, common_shape};

use super::{Expression, Lowering, ScalarFacts, Value, element, signedness, unsupported, validate_tile};

impl Value {
    /// Returns the window of the tile with the given `shape` at `offsets` relative to this window. Only the surviving
    /// axes move. The enclosing limits and the validity of any fixed coordinates still constrain the access.
    pub(super) fn offset_window(&self, shape: &[usize], offsets: &[Self], partition: bool) -> Result<Self, Error> {
        let Self::Reference { parameter, starts, limits, axes, fixed, validity, .. } = self else { unreachable!() };

        let mut offset_starts = Vec::with_capacity(starts.len());
        for (start, offset) in starts.iter().zip(offsets) {
            offset_starts.push(Expression::add(start.clone(), offset.expression()?.clone()));
        }

        Ok(Self::Reference {
            parameter: *parameter,
            starts: offset_starts,
            shape: shape.to_vec(),
            limits: limits.clone(),
            axes: axes.clone(),
            fixed: fixed.clone(),
            validity: validity.clone(),
            partition,
        })
    }
}

impl<E: CuTileExtension> ScalarFacts<'_, E> {
    /// Checks that every tile offset is a multiple of its extent and the tile fits its enclosing matrix window.
    /// A clamped tile index can include the first completely masked tile in its type even when a counted loop visits
    /// only full tiles. In that case use the proven range of the loop index before conversion.
    pub(super) fn partition_tile(
        &self,
        base: &Value,
        shape: &[usize],
        offsets: &[AtomId],
        induction: Option<&Range<i64>>,
    ) -> bool {
        let Value::Reference { partition: true, shape: window, .. } = base else { return false };
        let dimension = |id: AtomId| match self.region.atoms()[id.index()].r#type().into_owned() {
            ArrayIrType::Dimension(dimension) => dimension,
            _ => unreachable!(),
        };

        window.iter().zip(shape).zip(offsets).all(|((&size, &width), &offset)| {
            if width == 0 || !size.is_multiple_of(width) {
                return false;
            }

            if let Some(start) = dimension(offset).extent() {
                return start < size && start.is_multiple_of(width);
            }

            let Some(product) = self.producers[offset.index()] else { return false };
            let (KernelOperation::Portable(ArrayIrOperation::Dimension(DimensionOperation::Mul(_))), [index, scale]) =
                (product.operation(), product.inputs())
            else {
                return false;
            };

            if dimension(*scale).extent() != Some(width) {
                return false;
            }

            let count = size / width;
            if dimension(*index).maximum_extent().is_some_and(|maximum| maximum < count) {
                return true;
            }

            let Some(conversion) = self.producers[index.index()] else { return false };

            matches!(conversion.operation(), KernelOperation::Portable(ArrayIrOperation::DimensionFromScalar(_)))
                && self.proves_extent(conversion.inputs()[0], induction, &(0..=count - 1))
        })
    }
}

impl Lowering {
    /// Normalizes a dynamic reference index relative to the current view. Widen before adding the extent once to
    /// negative indices. Selecting the addend first avoids overflowing on a large positive signed index. Unsigned
    /// indices, including `u64`, retain their full range until the upper clamp.
    fn dynamic_index(
        &mut self,
        operation: &'static str,
        index: &Expression,
        data_type: DataType,
        extent: usize,
    ) -> Result<TileValue, Error> {
        if extent == 0 {
            return Err(unsupported(operation, "cannot index an empty reference axis"));
        }

        let mut index = self.converted(operation, index, data_type, DataType::I64)?;
        if data_type.is_signed() {
            let zero = self.function.scalar(ScalarType::I64, 0)?;
            let size = self.function.scalar(ScalarType::I64, extent as u64)?;
            let negative = self.function.compare(ComparisonDirection::LessThan, index, zero, Signedness::Signed)?;
            let shift = self.function.select(negative, size, zero)?;
            index = self.function.add(index, shift)?;
            index = self.function.maximum(index, zero, Signedness::Signed)?;
        }

        let last = self.function.scalar(ScalarType::I64, (extent - 1) as u64)?;
        self.function.minimum(index, last, signedness(data_type))
    }

    /// Consumes one binding per dynamic index in the order of the verified transform sequence.
    pub(super) fn apply_transforms(
        &mut self,
        operation: &'static str,
        reference: &mut Value,
        transforms: &[ArrayReferenceTransform],
        bindings: &[Value],
        types: &[ArrayIrType],
    ) -> Result<(), Error> {
        let mut bindings = bindings.iter().zip(types);
        for transform in transforms {
            self.charge(1)?;
            let Value::Reference { starts, shape, limits, axes, fixed, validity, partition, .. } = reference else {
                return Err(unsupported(operation, "expected a global reference"));
            };
            *partition = false;

            match transform {
                ArrayReferenceTransform::Index { axis, index } => {
                    let relative = match index {
                        ArrayReferenceTransformIndex::Static(index) => Expression::dimension(*index),
                        ArrayReferenceTransformIndex::Dynamic => {
                            let Some((value, ArrayIrType::Array(r#type))) = bindings.next() else {
                                return Err(unsupported(
                                    operation,
                                    "dynamic reference index requires a scalar binding",
                                ));
                            };
                            Expression::Tile(self.dynamic_index(
                                operation,
                                value.expression()?,
                                r#type.data_type(),
                                shape[*axis],
                            )?)
                        }
                    };

                    let coordinate = Expression::add(starts.remove(*axis), relative);
                    let coordinate = Expression::Tile(self.emit(&coordinate)?);
                    validity.push(Expression::less_than(coordinate.clone(), limits.remove(*axis)));
                    fixed[axes.remove(*axis)] = Some(coordinate);
                    shape.remove(*axis);
                }
                ArrayReferenceTransform::Slice { axes: selections } => {
                    if selections.iter().any(|selection| selection.stride() != 1) {
                        return Err(unsupported(operation, "strided reference transforms are unsupported"));
                    }

                    for (axis, selection) in selections.iter().enumerate() {
                        let start = Expression::add(starts[axis].clone(), Expression::dimension(selection.start()));
                        starts[axis] = Expression::Tile(self.emit(&start)?);
                        let end = Expression::add(starts[axis].clone(), Expression::dimension(selection.size()));
                        let limit = Expression::minimum(limits[axis].clone(), end);
                        limits[axis] = Expression::Tile(self.emit(&limit)?);
                        shape[axis] = selection.size();
                    }
                }
            }
        }

        Ok(())
    }

    /// Returns the mask of the logical elements of an intermediate tile with the logical `shape`, which excludes its
    /// physical padding.
    pub(super) fn shape_mask(&mut self, shape: &[usize]) -> Result<Expression, Error> {
        let mut mask = None;
        for (axis, &extent) in shape.iter().enumerate() {
            let mut dimensions = vec![1; shape.len()];
            dimensions[axis] = extent.max(1).next_power_of_two() as i64;
            let index = self.function.iota(dimensions[axis], ScalarType::I32)?;
            let index = self.function.reshape(index, &dimensions)?;
            let valid =
                Expression::less_than(Expression::Tile(index), Expression::Scalar(ScalarType::I32, extent as u64));
            mask = Some(match mask {
                Some(mask) => Expression::and(mask, valid),
                None => valid,
            });
        }

        Ok(mask.unwrap_or(Expression::TRUE))
    }

    /// Returns the parameter of a global window, its global element indices along the physical parameter axes, and its
    /// validity mask, which excludes logical tile padding, elements beyond the enclosing window, and indexed axis
    /// coordinates outside their window. A window into a rank-0 parameter selects its only element, which is always
    /// valid.
    pub(super) fn window(
        &mut self,
        operation: &'static str,
        reference: &Value,
    ) -> Result<(usize, Vec<Expression>, Expression), Error> {
        let Value::Reference { parameter, starts, shape, limits, axes, fixed, validity, .. } = reference else {
            unreachable!()
        };

        validate_tile(operation, shape)?;

        if fixed.is_empty() {
            return Ok((*parameter, vec![Expression::dimension(0)], Expression::TRUE));
        }

        let mut indices = fixed.clone();
        let mut mask = None;
        for (axis, ((&extent, start), limit)) in shape.iter().zip(starts).zip(limits).enumerate() {
            let mut dimensions = vec![1; shape.len()];
            dimensions[axis] = extent.max(1).next_power_of_two() as i64;
            let local = self.function.iota(dimensions[axis], ScalarType::I64)?;
            let local = self.function.reshape(local, &dimensions)?;
            let start = self.emit(start)?;
            let index = Expression::Tile(self.function.add(start, local)?);
            let valid = Expression::and(
                Expression::less_than(Expression::Tile(local), Expression::dimension(extent)),
                Expression::less_than(index.clone(), limit.clone()),
            );
            mask = Some(match mask {
                Some(mask) => Expression::and(mask, valid),
                None => valid,
            });
            indices[axes[axis]] = Some(index);
        }

        for condition in validity {
            mask = Some(match mask {
                Some(mask) => Expression::and(mask, condition.clone()),
                None => condition.clone(),
            });
        }

        Ok((*parameter, indices.into_iter().map(Option::unwrap).collect(), mask.unwrap_or(Expression::TRUE)))
    }

    /// Returns the parameter and global element indices of a global window together with the intersection of its
    /// validity mask with the explicit Boolean tile `mask`.
    pub(super) fn masked_window(
        &mut self,
        operation: &'static str,
        reference: &Value,
        mask: &Expression,
    ) -> Result<(usize, Vec<Expression>, TileValue), Error> {
        let (parameter, indices, validity) = self.window(operation, reference)?;
        let mask = if validity == Expression::TRUE { mask.clone() } else { Expression::and(validity, mask.clone()) };
        Ok((parameter, indices, self.emit(&mask)?))
    }

    /// Computes the parameter index, element pointers, and validity mask bounded by the runtime extents of `reference`
    /// once so read-modify-write and atomic updates do not emit address and bounds expressions twice.
    pub(super) fn window_pointers(
        &mut self,
        operation: &'static str,
        reference: &Value,
    ) -> Result<(usize, TileValue, TileValue), Error> {
        let (parameter, indices, mask) = self.window(operation, reference)?;
        let indices = self.emit_all(&indices)?;
        let mask = self.emit(&mask)?;
        let (pointers, mask) = self.element_pointers(parameter, &indices, mask)?;
        Ok((parameter, pointers, mask))
    }

    /// Appends the address arithmetic of an access to the elements of parameter `parameter` at `indices`, which has one
    /// index tile per physical axis. Returns one pointer per element and the intersection of `mask` with the elements
    /// whose indices lie inside the runtime extents of the parameter. The `i32` extents are sign-extended and compared
    /// as unsigned integers, so one comparison rejects negative and out-of-bounds indices.
    pub(super) fn element_pointers(
        &mut self,
        parameter: usize,
        indices: &[TileValue],
        mask: TileValue,
    ) -> Result<(TileValue, TileValue), Error> {
        if self.function.r#type(self.globals[parameter].pointer).pointer_attribute()
            == Some(PointerAttribute::Multicast)
        {
            return Err(unsupported(
                KERNEL_CALL_OPERATION_NAME,
                "multicast access requires complete aligned power-of-two tiles and partition views",
            ));
        }

        let mut shape = Vec::new();
        for &index in indices {
            shape = common_shape(&shape, self.function.shape(index)?)?;
        }

        let mut bounds = None;
        let mut offset = None;
        for (axis, &index) in indices.iter().enumerate() {
            let index = self.function.broadcast(index, &shape)?;
            let extent = self.globals[parameter].extents[axis];
            let extent = self.function.extend(extent, ScalarType::I64, Signedness::Signed)?;
            let inside = self.function.compare(ComparisonDirection::LessThan, index, extent, Signedness::Unsigned)?;
            bounds = Some(match bounds {
                Some(bounds) => self.function.and(bounds, inside)?,
                None => inside,
            });

            let stride = self.globals[parameter].strides[axis];
            let scaled = if stride == 1 {
                index
            } else {
                let stride = self.function.scalar(ScalarType::I64, stride as u64)?;
                self.function.multiply(index, stride)?
            };
            offset = Some(match offset {
                Some(offset) => self.function.add(offset, scaled)?,
                None => scaled,
            });
        }

        // Every parameter has at least one physical axis.
        let pointers = self.function.offset(self.globals[parameter].pointer, offset.unwrap())?;
        let mask = self.function.broadcast(mask, &shape)?;
        let mask = self.function.and(bounds.unwrap(), mask)?;
        Ok((pointers, mask))
    }

    /// Appends the load of the elements of parameter `parameter` at `indices` that `mask` selects. Every other element
    /// of the result is the corresponding element of `other`, or zero without it.
    fn gather(
        &mut self,
        operation: &'static str,
        parameter: usize,
        indices: &[Expression],
        mask: &Expression,
        other: Option<&Expression>,
    ) -> Result<TileValue, Error> {
        let indices = self.emit_all(indices)?;
        let mask = self.emit(mask)?;
        let other = other.map(|other| self.emit(other)).transpose()?;
        let (pointers, mask) = self.element_pointers(parameter, &indices, mask)?;
        let padding = match other {
            Some(other) => other,
            None => self.function.scalar(element(operation, self.globals[parameter].data_type)?, 0)?,
        };
        self.function.load_pointers(pointers, mask, padding)
    }

    /// Appends the store of the elements of `value` that `mask` selects to parameter `parameter` at `indices`.
    pub(super) fn scatter(
        &mut self,
        parameter: usize,
        indices: &[Expression],
        value: &Expression,
        mask: &Expression,
    ) -> Result<(), Error> {
        let indices = self.emit_all(indices)?;
        let value = self.emit(value)?;
        let mask = self.emit(mask)?;
        let (pointers, mask) = self.element_pointers(parameter, &indices, mask)?;
        self.function.store_pointers(pointers, value, mask)
    }

    /// Appends the load of the elements that `mask` selects and takes the corresponding element of `other` for every
    /// other element. Selecting explicitly preserves a non-uniform fallback tile.
    pub(super) fn masked_gather(
        &mut self,
        operation: &'static str,
        parameter: usize,
        indices: &[Expression],
        mask: TileValue,
        other: &Expression,
    ) -> Result<TileValue, Error> {
        let loaded = self.gather(operation, parameter, indices, &Expression::Tile(mask), None)?;
        let other = self.emit(other)?;
        self.function.select(mask, loaded, other)
    }

    /// Returns an unpadded partition and its tile coordinates for complete accesses. The start is a non-negative
    /// multiple of the tile extent and cannot exceed the signed `i32` parameter extent.
    fn partition(
        &mut self,
        operation: &'static str,
        reference: &Value,
    ) -> Result<Option<(TileValue, Vec<TileValue>)>, Error> {
        let Value::Reference { parameter, starts, shape, partition: true, .. } = reference else { return Ok(None) };
        if !shape.iter().all(|extent| extent.is_power_of_two()) {
            return Ok(None);
        }

        validate_tile(operation, shape)?;

        let global = &self.globals[*parameter];
        let dimensions = shape.iter().map(|&extent| extent as i32).collect::<Vec<_>>();
        let view = self.function.partition_view(global.view, &dimensions, None)?;
        let mut indices = Vec::with_capacity(dimensions.len());
        for (start, &dimension) in starts.iter().zip(&dimensions) {
            let start = self.emit(start)?;
            let start = self.function.truncate(start, ScalarType::I32)?;
            indices.push(if dimension == 1 {
                start
            } else {
                let width = self.function.scalar(ScalarType::I32, dimension as u64)?;
                self.function.integer_divide(start, width, Signedness::Unsigned)?
            });
        }

        Ok(Some((view, indices)))
    }

    /// Appends the load of a clipped global window, whose invalid elements are those of `other`, or zero without it.
    pub(super) fn read(
        &mut self,
        operation: &'static str,
        reference: &Value,
        other: Option<&Expression>,
    ) -> Result<TileValue, Error> {
        if let Some((view, indices)) = self.partition(operation, reference)? {
            return self.function.load(view, &indices);
        }
        let (parameter, indices, mask) = self.window(operation, reference)?;
        if matches!(reference, Value::Reference { fixed, .. } if fixed.is_empty()) {
            // A rank-0 parameter has one physical element, which is the only tile of a partition view with one element
            // per tile.
            let index = self.function.scalar(ScalarType::I32, 0)?;

            let view = self.function.partition_view(self.globals[parameter].view, &[1], None)?;
            let element = self.function.load(view, &[index])?;
            return self.function.reshape(element, &[]);
        }

        self.gather(operation, parameter, &indices, &mask, other)
    }

    /// Appends the store of `value` to the valid elements of a global window.
    pub(super) fn write(
        &mut self,
        operation: &'static str,
        reference: &Value,
        value: &Expression,
    ) -> Result<(), Error> {
        if let Some((view, indices)) = self.partition(operation, reference)? {
            let value = self.emit(value)?;
            return self.function.store(view, &indices, value);
        }
        let (parameter, indices, mask) = self.window(operation, reference)?;
        if matches!(reference, Value::Reference { fixed, .. } if fixed.is_empty()) {
            let index = self.function.scalar(ScalarType::I32, 0)?;
            let value = self.emit(value)?;
            let element = self.function.reshape(value, &[1])?;
            let view = self.function.partition_view(self.globals[parameter].view, &[1], None)?;
            return self.function.store(view, &[index], element);
        }

        self.scatter(parameter, &indices, value, &mask)
    }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Array, ArrayIrValue, ArraySliceAxis, ArrayType, Placeholder, ProgramBuilder, ReferenceReadOperation,
        ReferenceWriteOperation, Typed,
    };
    use ryft_kernels::{
        Grid, KernelCallOperation, KernelDefinition, KernelOperation, KernelParameter, KernelParameterAccess,
    };
    use ryft_macros::kernel;

    use crate::kernels::cutile::lowering::tests::{empty_lowering, lowered};
    use crate::kernels::cutile::tests::cache_update;
    use crate::kernels::cutile::tiles::tile;

    use super::*;

    #[test]
    fn test_value_offset_window() {
        let fixed = Expression::dimension(4);
        let valid = Expression::less_than(fixed.clone(), Expression::dimension(5));
        let window = Value::Reference {
            parameter: 1,
            starts: vec![Expression::dimension(2)],
            shape: vec![7],
            limits: vec![Expression::dimension(9)],
            axes: vec![1],
            fixed: vec![Some(fixed.clone()), None],
            validity: vec![valid.clone()],
            partition: false,
        };

        let offset = Value::Expression(Expression::dimension(6));
        assert_eq!(
            window.offset_window(&[3], &[offset], false).unwrap(),
            Value::Reference {
                parameter: 1,
                starts: vec![Expression::add(Expression::dimension(2), Expression::dimension(6))],
                shape: vec![3],
                limits: vec![Expression::dimension(9)],
                axes: vec![1],
                fixed: vec![Some(fixed), None],
                validity: vec![valid],
                partition: false,
            },
        );
    }

    #[test]
    fn test_scalar_facts_partition_tile() {
        #[kernel(crate = "ryft_kernels")]
        fn sum(
            #[input(data_type = F32, rank = 2)] input: &Array,
            #[output(data_type = F32, shape = [2, 2])] output: &mut Array,
        ) {
            let tiles = input.tiles([2, 2]).pad(7.0);
            let mut total = zeros::<f32>([2, 2]);
            for column in 0..2 {
                total += tiles.load([0, column]);
            }
            output.store(total);
        }

        // The same induction visits two full tiles, a partial tile or a completely masked tile. Only the first case may
        // use a partition load. In particular, divisibility alone would admit the last case.
        for (width, expected) in
            [(4, vec![2f32, 4.0, 10.0, 12.0]), (3, vec![2.0, 8.0, 8.0, 11.0]), (2, vec![7.0, 8.0, 9.0, 10.0])]
        {
            let input = Array::matrix(2, width, (0..2 * width).map(|i| i as f32).collect()).unwrap();
            let definition = sum::definition(&input.r#type()).unwrap();
            let expected = Array::matrix(2, 2, expected).unwrap();
            assert_eq!(definition.interpret(vec![input], 1), Ok(vec![expected]));

            let module = lowered(&definition);
            assert_eq!(module.text().matches(" = load_view_tko ").count(), usize::from(width == 4));
            assert_eq!(module.text().matches(" = load_ptr_tko ").count(), usize::from(width != 4));
            assert_eq!(module.text().matches(" = store_view_tko ").count(), 1);
        }
    }

    #[test]
    fn test_scalar_facts_partition_tile_store() {
        #[kernel(crate = "ryft_kernels")]
        fn replace(
            #[input(data_type = I32, rank = 2)] tile: &Array,
            #[inout(data_type = I32, rank = 2)] target: &mut Array,
        ) {
            let destination = target.tiles([2, 2]);
            destination.store([0, 1], tile.load());
        }

        let tile = Array::matrix(2, 2, vec![1i32, 2, 3, 4]).unwrap();
        for (width, expected) in
            [(4, vec![0i32, 0, 1, 2, 0, 0, 3, 4]), (3, vec![0, 0, 1, 0, 0, 3]), (2, vec![0, 0, 0, 0])]
        {
            let target = Array::matrix(2, width, vec![0i32; 2 * width]).unwrap();
            let definition = replace::definition(&tile.r#type(), &target.r#type()).unwrap();
            let expected = Array::matrix(2, width, expected).unwrap();
            assert_eq!(definition.interpret(vec![tile.clone(), target], 1), Ok(vec![expected]));

            let module = lowered(&definition);
            assert_eq!(module.text().matches(" = store_view_tko ").count(), usize::from(width == 4));
            assert_eq!(module.text().matches(" = store_ptr_tko ").count(), usize::from(width != 4));
        }
    }

    #[test]
    fn test_lowering_dynamic_index() {
        // The second block has a padded row. Both blocks have a padded column at the end of the slice. Removing both
        // axes must retain each coordinate's validity.
        #[kernel(crate = "ryft_kernels", grid(i = 2))]
        fn selected(
            #[input(data_type = I32, rank = 2, block = [2, 3], index = [i, 0], boundary = masked)] input: &Array,
            #[input(data_type = I64, rank = 0)] row: &Array,
            #[input(data_type = U64, rank = 0)] column: &Array,
            #[output(data_type = Boolean, shape = [2], block = [1], index = [i])] mask: &mut Array,
        ) {
            let view = input.slice([.., 1..3]).dynamic_index(0, row.load()).dynamic_index(0, column.load());
            mask.index(0, 0).store(view.window_mask());
        }

        let input = Array::matrix(3, 2, (1i32..=6).collect()).unwrap();
        let definition =
            selected::definition(&input.r#type(), &ArrayType::scalar(DataType::I64), &ArrayType::scalar(DataType::U64))
                .unwrap();

        for (row, column, mask) in [
            (i64::MIN, 0, [true, true]),
            (-2, 0, [true, true]),
            (-1, 0, [true, false]),
            (0, 0, [true, true]),
            (1, 0, [true, false]),
            (i64::MAX, 0, [true, false]),
            (0, 1, [false, false]),
            (0, 1 << 32, [false, false]),
            (0, 1 << 63, [false, false]),
            (0, u64::MAX, [false, false]),
        ] {
            let inputs = vec![input.clone(), Array::scalar(row).unwrap(), Array::scalar(column).unwrap()];
            let expected = Array::vector(mask.to_vec()).unwrap();
            assert_eq!(definition.interpret(inputs, 2), Ok(vec![expected]));
        }

        // Both coordinates are clamped relative to the slice. Compare their absolute positions with the clipped limits
        // and store the conjunction, even after indexing has removed both axes.
        let module = lowered(&definition);
        assert_eq!(module.grid(), [2, 1, 1]);
        assert_eq!(
            module.text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<i32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<i32>, \
                      %4: tile<i32>, %5: tile<ptr<i64>>, %6: tile<i32>, %7: tile<i32>, %8: tile<ptr<i64>>, \
                      %9: tile<i32>, %10: tile<i32>, %11: tile<ptr<i1>>, %12: tile<i32>, %13: tile<i32>) {
                    %14 = make_token : token
                    %15 = assume div_by<2>, %12 : tile<i32>
                    %16 = assume bounded<0, ?>, %6 : tile<i32>
                    %17 = make_tensor_view %5, shape = [%16], strides = [1] : tile<i32> -> \
                        tensor_view<?xi64, strides=[1]>
                    %18 = assume bounded<0, ?>, %9 : tile<i32>
                    %19 = make_tensor_view %8, shape = [%18], strides = [1] : tile<i32> -> \
                        tensor_view<?xi64, strides=[1]>
                    %20 = assume bounded<0, ?>, %15 : tile<i32>
                    %21 = assume div_by<2>, %20 : tile<i32>
                    %22, %23, %24 = get_tile_block_id : tile<i32>
                    %25 = exti %22 signed : tile<i32> -> tile<i64>
                    %26 = constant <i64: 2> : tile<i64>
                    %27 = remi %25, %26 signed : tile<i64>
                    %28 = constant <i64: 0> : tile<i64>
                    %29 = cmpi less_than %27, %28, signed : tile<i64> -> tile<i1>
                    %30 = constant <i1: 0> : tile<i1>
                    %31 = xori %29, %30 : tile<i1>
                    %32 = cmpi not_equal %27, %28, signed : tile<i64> -> tile<i1>
                    %33 = andi %31, %32 : tile<i1>
                    %34 = addi %27, %26 : tile<i64>
                    %35 = select %33, %34, %27 : tile<i1>, tile<i64>
                    %36 = constant <i64: 2> : tile<i64>
                    %37 = muli %35, %36 : tile<i64>
                    %38 = constant <i64: 1> : tile<i64>
                    %39 = muli %35, %38 : tile<i64>
                    %40 = constant <i32: 0> : tile<i32>
                    %41 = make_partition_view %17 : partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>
                    %42, %43 = load_view_tko weak %41[%40] token = %14 : \
                        partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>, tile<i32> -> tile<1xi64>, token
                    %44 = join_tokens %14, %43 : token
                    %45 = reshape %42 : tile<1xi64> -> tile<i64>
                    %46 = constant <i32: 0> : tile<i32>
                    %47 = make_partition_view %19 : partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>
                    %48, %49 = load_view_tko weak %47[%46] token = %14 : \
                        partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>, tile<i32> -> tile<1xi64>, token
                    %50 = join_tokens %44, %49 : token
                    %51 = reshape %48 : tile<1xi64> -> tile<i64>
                    %52 = constant <i64: 0> : tile<i64>
                    %53 = addi %37, %52 : tile<i64>
                    %54 = constant <i64: 2> : tile<i64>
                    %55 = addi %37, %54 : tile<i64>
                    %56 = constant <i64: 3> : tile<i64>
                    %57 = mini %55, %56 signed : tile<i64>
                    %58 = constant <i64: 2> : tile<i64>
                    %59 = addi %53, %58 : tile<i64>
                    %60 = mini %57, %59 signed : tile<i64>
                    %61 = constant <i64: 0> : tile<i64>
                    %62 = constant <i64: 1> : tile<i64>
                    %63 = addi %61, %62 : tile<i64>
                    %64 = constant <i64: 0> : tile<i64>
                    %65 = constant <i64: 3> : tile<i64>
                    %66 = addi %64, %65 : tile<i64>
                    %67 = constant <i64: 2> : tile<i64>
                    %68 = mini %66, %67 signed : tile<i64>
                    %69 = constant <i64: 2> : tile<i64>
                    %70 = addi %63, %69 : tile<i64>
                    %71 = mini %68, %70 signed : tile<i64>
                    %72 = constant <i64: 0> : tile<i64>
                    %73 = constant <i64: 2> : tile<i64>
                    %74 = cmpi less_than %45, %72, signed : tile<i64> -> tile<i1>
                    %75 = select %74, %73, %72 : tile<i1>, tile<i64>
                    %76 = addi %45, %75 : tile<i64>
                    %77 = maxi %76, %72 signed : tile<i64>
                    %78 = constant <i64: 1> : tile<i64>
                    %79 = mini %77, %78 signed : tile<i64>
                    %80 = addi %53, %79 : tile<i64>
                    %81 = constant <i64: 1> : tile<i64>
                    %82 = mini %51, %81 unsigned : tile<i64>
                    %83 = addi %63, %82 : tile<i64>
                    %84 = cmpi less_than %80, %60, signed : tile<i64> -> tile<i1>
                    %85 = cmpi less_than %83, %71, signed : tile<i64> -> tile<i1>
                    %86 = andi %84, %85 : tile<i1>
                    %87 = constant <i64: 0> : tile<i64>
                    %88 = addi %39, %87 : tile<i64>
                    %89 = constant <i64: 1> : tile<i64>
                    %90 = addi %39, %89 : tile<i64>
                    %91 = cmpi less_than %88, %90, signed : tile<i64> -> tile<i1>
                    %92 = exti %21 signed : tile<i32> -> tile<i64>
                    %93 = cmpi less_than %88, %92, unsigned : tile<i64> -> tile<i1>
                    %94 = offset %11, %88 : tile<ptr<i1>>, tile<i64> -> tile<ptr<i1>>
                    %95 = andi %93, %91 : tile<i1>
                    %96 = store_ptr_tko weak %94, %86, %95 token=%50 : tile<ptr<i1>>, tile<i1>, tile<i1> -> token
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lowering_dynamic_index_cache_update() {
        let update = cache_update();
        let values = Array::vector(vec![1i32, 2, 3, 4, 5, 6]).unwrap();
        let initial = Array::matrix(3, 6, (10..28).collect::<Vec<i32>>()).unwrap();
        for (row, position) in [(1, 1), (-1, 2), (-3, 0), (-100, 0), (100, 2), (i32::MIN, 0), (i32::MAX, 2)] {
            let mut expected = initial.elements::<i32>().unwrap();
            expected[position * 6..position * 6 + 6].copy_from_slice(&[1, 2, 3, 4, 5, 6]);
            let inputs = vec![Array::scalar(row).unwrap(), values.clone(), initial.clone()];
            assert_eq!(update.interpret(inputs, 1), Ok(vec![Array::matrix(3, 6, expected).unwrap()]));
        }
        let module = lowered(&update);
        assert_eq!(module.grid(), [1, 1, 1]);

        // Each of the two source loads precedes its clipped destination store. The row index is clamped independently
        // of the checked conversion of each tile coordinate.
        let operations = module
            .text()
            .lines()
            .filter_map(|line| line.split_once(" = ")?.1.split_whitespace().next())
            .filter(|name| matches!(*name, "load_ptr_tko" | "maxi" | "mini" | "store_ptr_tko"))
            .collect::<Vec<_>>();
        assert_eq!(operations, ["load_ptr_tko", "maxi", "mini", "store_ptr_tko"].repeat(2));
        let batch = update.batched(2, &[Some(0), Some(0), Some(0)], 10).unwrap();
        assert_eq!(lowered(&batch).grid(), [2, 1, 1]);
    }

    #[test]
    fn test_lowering_apply_transforms() {
        let mut lowering = empty_lowering(10);
        let window = Value::Reference {
            parameter: 0,
            starts: vec![Expression::dimension(8)],
            shape: vec![4],
            limits: vec![Expression::dimension(12)],
            axes: vec![0],
            fixed: vec![None],
            validity: vec![],
            partition: false,
        };

        // The slice materializes its start and limit once. Indexing removes the axis and retains its validity.
        let mut reference = window.clone();
        lowering
            .apply_transforms(
                "reference_read",
                &mut reference,
                &[ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 2, 1)] }],
                &[],
                &[],
            )
            .unwrap();

        let Value::Reference { starts, shape, limits, .. } = &reference else { unreachable!() };
        let (Expression::Tile(start), Expression::Tile(limit)) = (&starts[0], &limits[0]) else { unreachable!() };
        let (start, limit) = (*start, *limit);
        assert_eq!(shape, &[2]);
        assert_eq!(lowering.function.r#type(start), &tile(&[], ScalarType::I64));
        assert_eq!(lowering.function.r#type(limit), &tile(&[], ScalarType::I64));

        lowering
            .apply_transforms(
                "reference_read",
                &mut reference,
                &[ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(1) }],
                &[],
                &[],
            )
            .unwrap();

        let Value::Reference { starts, shape, limits, axes, fixed, validity, .. } = &reference else { unreachable!() };
        assert_eq!((starts.len(), shape.len(), limits.len(), axes.len()), (0, 0, 0, 0));
        let [Some(Expression::Tile(coordinate))] = fixed.as_slice() else { unreachable!() };
        let coordinate = *coordinate;
        assert_eq!(lowering.function.r#type(coordinate), &tile(&[], ScalarType::I64));
        assert_eq!(validity, &[Expression::less_than(Expression::Tile(coordinate), Expression::Tile(limit))]);
        assert_eq!(lowering.remaining, 8);

        for (transform, expected) in [
            (
                ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic },
                "dynamic reference index requires a scalar binding",
            ),
            (
                ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 1, 2)] },
                "strided reference transforms are unsupported",
            ),
        ] {
            let mut reference = window.clone();
            assert!(matches!(
                lowering.apply_transforms("reference_read", &mut reference, &[transform], &[], &[]),
                Err(Error::Unsupported { operation: "reference_read", reason }) if reason == expected,
            ));
        }
    }

    #[test]
    fn test_lowering_shape_mask() {
        let mut lowering = empty_lowering(10);
        assert_eq!(lowering.shape_mask(&[]).unwrap(), Expression::TRUE);

        // Each axis compares one `i32` iota over its physical extent, reshaped along that axis, with its logical
        // extent.
        let mask = lowering.shape_mask(&[2, 3]).unwrap();
        let Expression::And(rows, columns) = &mask else { unreachable!() };
        let (Expression::LessThan(rows, _), Expression::LessThan(columns, _)) = (rows.as_ref(), columns.as_ref())
        else {
            unreachable!()
        };
        let (Expression::Tile(rows), Expression::Tile(columns)) = (rows.as_ref(), columns.as_ref()) else {
            unreachable!()
        };

        let (rows, columns) = (*rows, *columns);
        assert_eq!(
            mask,
            Expression::and(
                Expression::less_than(Expression::Tile(rows), Expression::Scalar(ScalarType::I32, 2)),
                Expression::less_than(Expression::Tile(columns), Expression::Scalar(ScalarType::I32, 3)),
            ),
        );
        assert_eq!(lowering.function.r#type(rows), &tile(&[2, 1], ScalarType::I32));
        assert_eq!(lowering.function.r#type(columns), &tile(&[1, 4], ScalarType::I32));
    }

    #[test]
    fn test_lowering_window() {
        let mut lowering = empty_lowering(10);
        let reference = Value::Reference {
            parameter: 0,
            starts: vec![Expression::dimension(16)],
            shape: vec![3],
            limits: vec![Expression::dimension(18)],
            axes: vec![0],
            fixed: vec![None],
            validity: vec![],
            partition: false,
        };

        let (parameter, indices, mask) = lowering.window("reference_read", &reference).unwrap();
        assert_eq!(parameter, 0);
        let [Expression::Tile(index)] = indices.as_slice() else { unreachable!() };
        let Expression::And(local, _) = &mask else { unreachable!() };
        let Expression::LessThan(local, _) = local.as_ref() else { unreachable!() };
        let Expression::Tile(local) = local.as_ref() else { unreachable!() };

        let (index, local) = (*index, *local);
        assert_eq!(
            mask,
            Expression::and(
                Expression::less_than(Expression::Tile(local), Expression::dimension(3)),
                Expression::less_than(Expression::Tile(index), Expression::dimension(18)),
            ),
        );
        assert_eq!(lowering.function.r#type(local), &tile(&[4], ScalarType::I64));
        assert_eq!(lowering.function.r#type(index), &tile(&[4], ScalarType::I64));
    }

    #[test]
    fn test_lowering_partition() {
        #[kernel(crate = "ryft_kernels", grid(row = 2))]
        fn sum(
            #[input(data_type = F32, rank = 2, block = [2, 4], index = [row, 0])] input: &Array,
            #[output(data_type = F32, shape = [4, 2], block = [2, 2], index = [row, 0])] output: &mut Array,
        ) {
            let tiles = input.tiles([2, 2]).pad(7.0);
            output.store(tiles.load([0, 1]) + input.slice([.., 1..3]).load());
        }

        // The second column tile is always inside the mapped window. The slice has the same shape but starts halfway
        // through the first tile and must keep its original element coordinates.
        let input = Array::matrix(4, 4, (0..16).map(|i| i as f32).collect()).unwrap();
        let definition = sum::definition(&input.r#type()).unwrap();
        let expected = Array::matrix(4, 2, vec![3f32, 5.0, 11.0, 13.0, 19.0, 21.0, 27.0, 29.0]).unwrap();
        assert_eq!(definition.interpret(vec![input], 2), Ok(vec![expected]));

        let module = lowered(&definition);
        assert_eq!(module.text().matches(" = load_view_tko ").count(), 1);
        assert_eq!(module.text().matches(" = load_ptr_tko ").count(), 1);
    }

    #[test]
    fn test_lowering_read_indexed_reference() {
        // The read fixes coordinate 3 of the first axis once and reads two elements from coordinate 8 of the second.
        let input = ArrayType::new_static(DataType::F32, [4, 10]);
        let output = ArrayType::new_static(DataType::F32, [2]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(input, KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(output, KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();

        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let inputs = call.body_input_types().into_iter().map(|r#type| builder.add_input(r#type)).collect::<Vec<_>>();
        let read = ReferenceReadOperation::new().with_transforms(vec![
            ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(3) },
            ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(8, 2, 1)] },
        ]);
        let value = builder.add_instruction(read, vec![], vec![inputs[0]], None).unwrap()[0];
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[1], value], None)
            .unwrap();

        let definition =
            KernelDefinition::new(call, builder.build(vec![], vec![Placeholder; 2], vec![]).unwrap()).unwrap();
        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<i32>, \
                      %4: tile<i32>, %5: tile<ptr<f32>>, %6: tile<i32>, %7: tile<i32>) {
                    %8 = make_token : token
                    %9 = assume div_by<4>, %1 : tile<i32>
                    %10 = assume div_by<2>, %2 : tile<i32>
                    %11 = assume div_by<2>, %6 : tile<i32>
                    %12 = assume bounded<0, ?>, %9 : tile<i32>
                    %13 = assume div_by<4>, %12 : tile<i32>
                    %14 = assume bounded<0, ?>, %10 : tile<i32>
                    %15 = assume div_by<2>, %14 : tile<i32>
                    %16 = assume bounded<0, ?>, %11 : tile<i32>
                    %17 = assume div_by<2>, %16 : tile<i32>
                    %18 = constant <i64: 0> : tile<i64>
                    %19 = constant <i64: 3> : tile<i64>
                    %20 = addi %18, %19 : tile<i64>
                    %21 = constant <i64: 0> : tile<i64>
                    %22 = constant <i64: 8> : tile<i64>
                    %23 = addi %21, %22 : tile<i64>
                    %24 = constant <i64: 0> : tile<i64>
                    %25 = constant <i64: 10> : tile<i64>
                    %26 = addi %24, %25 : tile<i64>
                    %27 = constant <i64: 2> : tile<i64>
                    %28 = addi %23, %27 : tile<i64>
                    %29 = mini %26, %28 signed : tile<i64>
                    %30 = iota : tile<2xi64>
                    %31 = reshape %23 : tile<i64> -> tile<1xi64>
                    %32 = broadcast %31 : tile<1xi64> -> tile<2xi64>
                    %33 = addi %32, %30 : tile<2xi64>
                    %34 = constant <i64: 2> : tile<i64>
                    %35 = reshape %34 : tile<i64> -> tile<1xi64>
                    %36 = broadcast %35 : tile<1xi64> -> tile<2xi64>
                    %37 = cmpi less_than %30, %36, signed : tile<2xi64> -> tile<2xi1>
                    %38 = reshape %29 : tile<i64> -> tile<1xi64>
                    %39 = broadcast %38 : tile<1xi64> -> tile<2xi64>
                    %40 = cmpi less_than %33, %39, signed : tile<2xi64> -> tile<2xi1>
                    %41 = andi %37, %40 : tile<2xi1>
                    %42 = constant <i64: 0> : tile<i64>
                    %43 = constant <i64: 4> : tile<i64>
                    %44 = addi %42, %43 : tile<i64>
                    %45 = cmpi less_than %20, %44, signed : tile<i64> -> tile<i1>
                    %46 = reshape %45 : tile<i1> -> tile<1xi1>
                    %47 = broadcast %46 : tile<1xi1> -> tile<2xi1>
                    %48 = andi %41, %47 : tile<2xi1>
                    %49 = reshape %20 : tile<i64> -> tile<1xi64>
                    %50 = broadcast %49 : tile<1xi64> -> tile<2xi64>
                    %51 = exti %13 signed : tile<i32> -> tile<i64>
                    %52 = reshape %51 : tile<i64> -> tile<1xi64>
                    %53 = broadcast %52 : tile<1xi64> -> tile<2xi64>
                    %54 = cmpi less_than %50, %53, unsigned : tile<2xi64> -> tile<2xi1>
                    %55 = constant <i64: 10> : tile<i64>
                    %56 = reshape %55 : tile<i64> -> tile<1xi64>
                    %57 = broadcast %56 : tile<1xi64> -> tile<2xi64>
                    %58 = muli %50, %57 : tile<2xi64>
                    %59 = exti %15 signed : tile<i32> -> tile<i64>
                    %60 = reshape %59 : tile<i64> -> tile<1xi64>
                    %61 = broadcast %60 : tile<1xi64> -> tile<2xi64>
                    %62 = cmpi less_than %33, %61, unsigned : tile<2xi64> -> tile<2xi1>
                    %63 = andi %54, %62 : tile<2xi1>
                    %64 = addi %58, %33 : tile<2xi64>
                    %65 = reshape %0 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %66 = broadcast %65 : tile<1xptr<f32>> -> tile<2xptr<f32>>
                    %67 = offset %66, %64 : tile<2xptr<f32>>, tile<2xi64> -> tile<2xptr<f32>>
                    %68 = andi %63, %48 : tile<2xi1>
                    %69 = constant <f32: 0.0> : tile<f32>
                    %70 = reshape %69 : tile<f32> -> tile<1xf32>
                    %71 = broadcast %70 : tile<1xf32> -> tile<2xf32>
                    %72, %73 = load_ptr_tko weak %67, %68, %71 token=%8 : \
                        tile<2xptr<f32>>, tile<2xi1>, tile<2xf32> -> tile<2xf32>, token
                    %74 = join_tokens %8, %73 : token
                    %75 = iota : tile<2xi64>
                    %76 = constant <i64: 0> : tile<i64>
                    %77 = reshape %76 : tile<i64> -> tile<1xi64>
                    %78 = broadcast %77 : tile<1xi64> -> tile<2xi64>
                    %79 = addi %78, %75 : tile<2xi64>
                    %80 = constant <i64: 2> : tile<i64>
                    %81 = reshape %80 : tile<i64> -> tile<1xi64>
                    %82 = broadcast %81 : tile<1xi64> -> tile<2xi64>
                    %83 = cmpi less_than %75, %82, signed : tile<2xi64> -> tile<2xi1>
                    %84 = constant <i64: 0> : tile<i64>
                    %85 = constant <i64: 2> : tile<i64>
                    %86 = addi %84, %85 : tile<i64>
                    %87 = reshape %86 : tile<i64> -> tile<1xi64>
                    %88 = broadcast %87 : tile<1xi64> -> tile<2xi64>
                    %89 = cmpi less_than %79, %88, signed : tile<2xi64> -> tile<2xi1>
                    %90 = andi %83, %89 : tile<2xi1>
                    %91 = exti %17 signed : tile<i32> -> tile<i64>
                    %92 = reshape %91 : tile<i64> -> tile<1xi64>
                    %93 = broadcast %92 : tile<1xi64> -> tile<2xi64>
                    %94 = cmpi less_than %79, %93, unsigned : tile<2xi64> -> tile<2xi1>
                    %95 = reshape %5 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %96 = broadcast %95 : tile<1xptr<f32>> -> tile<2xptr<f32>>
                    %97 = offset %96, %79 : tile<2xptr<f32>>, tile<2xi64> -> tile<2xptr<f32>>
                    %98 = andi %94, %90 : tile<2xi1>
                    %99 = store_ptr_tko weak %97, %72, %98 token=%74 : \
                        tile<2xptr<f32>>, tile<2xf32>, tile<2xi1> -> token
                    return
                  }
                }
            "},
        );
    }
}
