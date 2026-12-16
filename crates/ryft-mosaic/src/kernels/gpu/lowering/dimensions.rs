//! Dimension arithmetic, scalar conversions and block mappings.
//!
//! A dimension travels through the program as a uniform MLIR index. [`validate_dimension`] checks both the
//! kernel body and each block mapping before lowering. Arithmetic whose bounds require a runtime assertion
//! needs ordered failure handling. A checked scalar conversion has a separate lowering that traps before
//! using an invalid extent.

use ryft_core::{
    ArrayIrOperation, ArrayIrValue, Atom, ComparisonDirection, DataType, DimensionFromScalarOperation,
    DimensionOperation, DimensionValue, Operation,
};
use ryft_kernels::BlockMapping;
use ryft_mlir::dialects::{arith, llvm, scf};
use ryft_mlir::{Block, DetachedBlock, TypeRef, UnknownLocationRef};

use crate::kernels::gpu::Error;
use crate::kernels::gpu::lowering::arrays::integer_predicate;
use crate::kernels::gpu::lowering::{Buffer, KernelValue, Lowering, append};

// TODO(eaplatanios): Review this module.

impl<'c, 't> Lowering<'c, 't> {
    /// Lowers dimension arithmetic when the type bounds prove that it cannot fail at runtime.
    pub(super) fn dimension(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        operation: &DimensionOperation<DimensionValue>,
        inputs: &[KernelValue<'c, 't>],
    ) -> Result<KernelValue<'c, 't>, Error> {
        validate_dimension(operation)?;
        match operation {
            DimensionOperation::Constant(operation) => self.index(block, operation.value().extent()),
            DimensionOperation::Add(_) => append(block, arith::addi(inputs[0], inputs[1], self.location)?),
            DimensionOperation::Sub(_) => append(block, arith::subi(inputs[0], inputs[1], self.location)?),
            DimensionOperation::SaturatingSub(_) => {
                let maximum = append(block, arith::maxui(inputs[0], inputs[1], self.location)?)?;
                append(block, arith::subi(maximum, inputs[1], self.location)?)
            }
            DimensionOperation::Mul(_) => append(block, arith::muli(inputs[0], inputs[1], self.location)?),
            DimensionOperation::Div(_) => append(block, arith::divui(inputs[0], inputs[1], self.location)?),
            DimensionOperation::Rem(_) => append(block, arith::remui(inputs[0], inputs[1], self.location)?),
            DimensionOperation::Min(_) => append(block, arith::minui(inputs[0], inputs[1], self.location)?),
            DimensionOperation::Max(_) => append(block, arith::maxui(inputs[0], inputs[1], self.location)?),
            DimensionOperation::Pow(_) => unreachable!(),
        }
    }

    /// Reads the scalar in every thread and traps before any out-of-bounds value can be used as an index.
    pub(super) fn dimension_from_scalar(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        operation: &DimensionFromScalarOperation,
        input: &Buffer<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let data_type = input.r#type.data_type();
        let value = self.read_scalar(block, input)?;
        let value = self.widen_index_scalar(block, value, data_type)?;

        if !operation.is_infallible_for(data_type) {
            let range = operation.input_extent_range(data_type).unwrap();
            let lower = self.literal(block, DataType::I64, *range.start() as u64)?;
            let upper = self.literal(block, DataType::I64, *range.end() as u64)?;
            let below = integer_predicate(ComparisonDirection::LessThan, data_type.is_signed());
            let above = integer_predicate(ComparisonDirection::GreaterThan, data_type.is_signed());
            let below = append(block, arith::cmpi(value, lower, below, self.location)?)?;
            let above = append(block, arith::cmpi(value, upper, above, self.location)?)?;
            let invalid = append(block, arith::ori(below, above, self.location)?)?;

            let mut failure = self.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
            failure.append_operation(llvm::intr_trap(self.location)?)?;
            failure.append_operation(scf::r#yield(&[], self.location)?)?;
            block.append_operation(scf::r#if(invalid, &[], failure.try_into()?, None, self.location)?)?;
        }

        append(block, arith::index_cast(value, self.mlir_context.index_type(), self.location)?)
    }

    /// Compares nonnegative dimension extents and publishes the Boolean result.
    pub(super) fn compare_dimensions(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        left: KernelValue<'c, 't>,
        direction: ComparisonDirection,
        right: KernelValue<'c, 't>,
        output: &Buffer<'c, 't>,
    ) -> Result<(), Error> {
        let predicate = integer_predicate(direction, false);
        let value = append(block, arith::cmpi(left, right, predicate, self.location)?)?;
        self.distributed(block, 1, |lowering, body, index| lowering.store(body, output, index, value))?;
        self.barrier(block)
    }

    /// Lowers the canonical flat mapping program to start indices, preserving instruction order and constant values.
    /// Specialize scalar prefetch first, then supply one dimension binding per declared mapping input.
    pub(super) fn mapping(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        mapping: &BlockMapping,
        coordinates: &[KernelValue<'c, 't>],
    ) -> Result<Vec<KernelValue<'c, 't>>, Error> {
        let program = mapping.program();
        if program.input_ids().len() != coordinates.len() {
            return Err(Error::Invalid {
                message: "block mapping coordinate count does not match its signature".to_owned(),
            });
        }

        let mut values = vec![None; program.atoms().len()];
        for (position, atom) in program.atoms().iter().enumerate() {
            if let Atom::Constant(ArrayIrValue::Dimension(value)) = atom {
                values[position] = Some(self.index(block, value.extent())?);
            }
        }
        for (input, value) in program.input_ids().iter().zip(coordinates) {
            values[input.index()] = Some(*value);
        }

        for instruction in program.instructions() {
            let ArrayIrOperation::Dimension(operation) = instruction.operation() else {
                unreachable!("BlockMapping construction admits only dimension operations");
            };
            let inputs = instruction.inputs().iter().map(|input| values[input.index()].unwrap()).collect::<Vec<_>>();
            let result = self.dimension(block, operation, &inputs)?;
            values[instruction.outputs()[0].index()] = Some(result);
        }
        Ok(program.output_ids().iter().map(|output| values[output.index()].unwrap()).collect())
    }
}

/// Checks the arithmetic shared by kernel bodies and block mappings. A scalar conversion can trap at the
/// conversion site. Checked dimension arithmetic also needs to preserve the order of its possible failures.
pub(super) fn validate_dimension(operation: &DimensionOperation<DimensionValue>) -> Result<(), Error> {
    if operation.effects().has_execution_effects() {
        return Err(Error::Unsupported {
            operation: operation.name(),
            reason: "checked dimension arithmetic requires ordered failure handling".to_owned(),
        });
    }
    if let DimensionOperation::Pow(_) = operation {
        return Err(Error::Unsupported {
            operation: operation.name(),
            reason: "dimension operation is outside the native arithmetic baseline".to_owned(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{
        Array, ArrayIrType, ArrayType, ConstantOperation, Context as CoreContext, DimensionAddOperation,
        DimensionBounds, DimensionDivOperation, DimensionMaxOperation, DimensionMinOperation, DimensionMulOperation,
        DimensionPowOperation, DimensionRemOperation, DimensionSubOperation, DimensionToScalarOperation, DimensionType,
        DimensionVariable, Placeholder, ProgramBuilder, ReferenceRead, ReferenceWrite, SaturatingSubOperation,
    };
    use ryft_kernels::{
        BoundaryPolicy, Grid, GridAxis, KernelCallOperation, KernelContextExtension, KernelDefinition, KernelParameter,
        KernelParameterAccess, ParameterWindow,
    };
    use ryft_mlir::dialects::arith::IntegerComparisonPredicate::{
        SignedGreaterThan, SignedLessThan, UnsignedGreaterThan, UnsignedLessThan,
    };
    use ryft_mlir::{BlockArgumentRef, Context, Operation as MlirOperation, Value};

    use crate::kernels::gpu::lowering::tests::{
        assert_serializes, integer_constant, lower_module, lowering, producer, scalar_extent_definition,
    };
    use crate::kernels::gpu::tests::{named_operations, operations};

    use super::*;

    #[test]
    fn test_lowering_dimension() {
        let mlir_context = Context::new();
        let location = mlir_context.unknown_location();
        let mut block = mlir_context.block(&[(mlir_context.index_type(), location); 2]);
        let left = block.argument(0).unwrap().as_ref();
        let right = block.argument(1).unwrap().as_ref();
        let lowering = lowering(&mlir_context, left, right);

        let constant = DimensionOperation::Constant(ConstantOperation::new(DimensionValue::constant(3).unwrap()));
        let value = lowering.dimension(&mut block, &constant, &[]).unwrap();
        assert_eq!(integer_constant(value), 3);

        let left_type = DimensionType::new("left", DimensionBounds::new(5, Some(9)).unwrap());
        let right_type = DimensionType::new("right", DimensionBounds::new(1, Some(5)).unwrap());
        for (operation, name) in [
            (DimensionOperation::Add(DimensionAddOperation::new(&left_type, &right_type).unwrap()), "arith.addi"),
            (DimensionOperation::Sub(DimensionSubOperation::new(&left_type, &right_type).unwrap()), "arith.subi"),
            (DimensionOperation::Mul(DimensionMulOperation::new(&left_type, &right_type).unwrap()), "arith.muli"),
            (DimensionOperation::Div(DimensionDivOperation::new(&left_type, &right_type).unwrap()), "arith.divui"),
            (DimensionOperation::Rem(DimensionRemOperation::new(&left_type, &right_type).unwrap()), "arith.remui"),
            (DimensionOperation::Min(DimensionMinOperation::new(&left_type, &right_type).unwrap()), "arith.minui"),
            (DimensionOperation::Max(DimensionMaxOperation::new(&left_type, &right_type).unwrap()), "arith.maxui"),
        ] {
            let value = lowering.dimension(&mut block, &operation, &[left, right]).unwrap();
            let instruction = producer(value);
            assert_eq!(instruction.name().as_str().unwrap(), name);
            assert_eq!(instruction.operand_value(0).unwrap(), left);
            assert_eq!(instruction.operand_value(1).unwrap(), right);
        }

        // Clamp the minuend first so unsigned subtraction cannot underflow.
        let subtraction = DimensionOperation::SaturatingSub(SaturatingSubOperation::new());
        let result = producer(lowering.dimension(&mut block, &subtraction, &[right, left]).unwrap());
        assert_eq!(result.name().as_str().unwrap(), "arith.subi");
        assert_eq!(result.operand_value(1).unwrap(), left);
        let maximum = producer(result.operand_value(0).unwrap());
        assert_eq!(maximum.name().as_str().unwrap(), "arith.maxui");
        assert_eq!(maximum.operand_value(0).unwrap(), right);
        assert_eq!(maximum.operand_value(1).unwrap(), left);
    }

    #[test]
    fn test_lowering_dimension_from_scalar() {
        for (data_type, source_operation, lower_predicate, upper_predicate) in [
            (DataType::I32, "arith.extsi", SignedLessThan, SignedGreaterThan),
            (DataType::I64, "memref.load", SignedLessThan, SignedGreaterThan),
            (DataType::U8, "arith.extui", UnsignedLessThan, UnsignedGreaterThan),
            (DataType::U32, "arith.extui", UnsignedLessThan, UnsignedGreaterThan),
            (DataType::U64, "memref.load", UnsignedLessThan, UnsignedGreaterThan),
        ] {
            let call = KernelCallOperation::new(
                Grid::empty(),
                vec![
                    KernelParameter::whole_array(ArrayType::scalar(data_type), KernelParameterAccess::ReadOnly)
                        .unwrap(),
                    KernelParameter::whole_array(ArrayType::scalar(DataType::I64), KernelParameterAccess::WriteOnly)
                        .unwrap(),
                ],
            )
            .unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let source = references[0].read()?;
                let dimension = context.bind(
                    ArrayIrOperation::DimensionFromScalar(DimensionFromScalarOperation::new(
                        DimensionVariable::new("extent", DimensionBounds::new(2, Some(5)).unwrap()).into(),
                    )),
                    vec![],
                    &[source],
                )?;
                let scalar = context.bind(
                    ArrayIrOperation::DimensionToScalar(DimensionToScalarOperation),
                    vec![],
                    &dimension,
                )?;
                references[1].write(&scalar[0])?;
                Ok(())
            })
            .unwrap();

            let mlir_context = Context::new();
            let module = lower_module(&mlir_context, &definition);

            // The trap fires when either end of the inclusive range is violated.
            let [trap] = named_operations(&module, "llvm.intr.trap");
            let guard = trap.parent_operation().unwrap().unwrap();
            assert_eq!(guard.name().as_str(), Ok("scf.if"));
            assert_eq!(trap.parent_block().unwrap().unwrap().parent_region().unwrap(), guard.region(0).unwrap());
            let invalid = producer(guard.operand_value(0).unwrap());
            assert_eq!(invalid.name().as_str(), Ok("arith.ori"));
            let checks = [0, 1].map(|index| producer(invalid.operand_value(index).unwrap()));
            let scalar = checks[0].operand_value(0).unwrap();
            assert_eq!(producer(scalar).name().as_str(), Ok(source_operation));
            for (check, predicate, bound) in [(checks[0], lower_predicate, 2), (checks[1], upper_predicate, 4)] {
                assert_eq!(check.name().as_str(), Ok("arith.cmpi"));
                assert_eq!(check.operand_value(0).unwrap(), scalar);
                assert_eq!(check.integer_attribute("predicate").unwrap().signless_value(), predicate as i64);
                assert_eq!(integer_constant(check.operand_value(1).unwrap()), bound);
            }
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_dimension_from_scalar_infallible() {
        let total = scalar_extent_definition(DimensionBounds::non_negative(Some(256)).unwrap());
        let mlir_context = Context::new();
        let module = lower_module(&mlir_context, &total);
        let checks = operations(&module)
            .into_iter()
            .map(|operation| operation.name().as_str().unwrap().to_owned())
            .filter(|name| matches!(name.as_str(), "arith.extui" | "llvm.intr.trap"))
            .collect::<Vec<_>>();
        assert_eq!(checks, ["arith.extui"]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_compare_dimensions() {
        let grid = Grid::new(vec![GridAxis::sequential(3)]).unwrap();
        let call = KernelCallOperation::from_windows(
            grid,
            vec![(
                ArrayType::scalar(DataType::Boolean),
                KernelParameterAccess::WriteOnly,
                ParameterWindow::BlockIndices {
                    block_shape: vec![],
                    boundary: BoundaryPolicy::InBounds,
                    indices: vec![],
                },
            )],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, coordinates)| {
            let predicate =
                coordinates[0].context().compare_dimension(&coordinates[0], ComparisonDirection::LessThan, 1)?;
            references[0].write(&predicate)
        })
        .unwrap();

        let mlir_context = Context::new();
        let module = lower_module(&mlir_context, &definition);

        let [comparison] = named_operations(&module, "arith.cmpi");
        assert_eq!(comparison.integer_attribute("predicate").unwrap().signless_value(), UnsignedLessThan as i64,);
        assert_eq!(comparison.operand_value(0).unwrap().cast::<BlockArgumentRef>().unwrap().argument_index(), 0);
        assert_eq!(integer_constant(comparison.operand_value(1).unwrap()), 1);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_mapping() {
        let mlir_context = Context::new();
        let location = mlir_context.unknown_location();
        let mut block = mlir_context.block(&[(mlir_context.index_type(), location)]);
        let coordinate = block.argument(0).unwrap().as_ref();
        let lowering = lowering(&mlir_context, coordinate, coordinate);

        let r#type = DimensionType::new("coordinate", DimensionBounds::new(0, Some(4)).unwrap());
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let input = builder.add_input(ArrayIrType::Dimension(r#type));
        let zero = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()));
        let program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![input, zero],
                vec![Placeholder],
                vec![Placeholder, Placeholder],
            )
            .unwrap();
        let mapping = BlockMapping::new(program, vec![1, 1], BoundaryPolicy::InBounds).unwrap();
        let values = lowering.mapping(&mut block, &mapping, &[coordinate]).unwrap();
        assert_eq!(values.len(), 2);
        assert_eq!(values[0], coordinate);
        assert_eq!(integer_constant(values[1]), 0);

        assert!(matches!(
            lowering.mapping(&mut block, &mapping, &[]),
            Err(Error::Invalid { message }) if message == "block mapping coordinate count does not match its signature",
        ));
    }

    #[test]
    fn test_validate_dimension() {
        let left = DimensionType::new("left", DimensionBounds::new(0, Some(8)).unwrap());
        let right = DimensionType::new("right", DimensionBounds::new(0, Some(4)).unwrap());
        let subtraction = DimensionOperation::Sub(DimensionSubOperation::new(&left, &right).unwrap());
        assert!(matches!(
            validate_dimension(&subtraction),
            Err(Error::Unsupported { operation: "dimension_sub", reason })
                if reason == "checked dimension arithmetic requires ordered failure handling",
        ));

        let power = DimensionOperation::Pow(DimensionPowOperation::new(&left, &right).unwrap());
        assert!(matches!(
            validate_dimension(&power),
            Err(Error::Unsupported { operation: "dimension_pow", reason })
                if reason == "dimension operation is outside the native arithmetic baseline",
        ));
    }
}
