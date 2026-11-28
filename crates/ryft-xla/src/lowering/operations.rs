use ryft_core::{
    NamedCompositeOperation, Operation as CoreOperation, OperationPayloadProjection, ProgramError, ScanOperation,
    Type as CoreType,
};
use ryft_mlir::ValueRef;

use crate::lowering::contexts::LoweringContext;
use crate::operations::composites::NamedCompositeImplementation;
use crate::{Error, Type};

pub use crate::lower_operation_variants;

/// Operations that can be lowered to StableHLO for XLA compilation. In [`Self::lower`], `Self` is the operation being
/// lowered. Its [`CoreOperation`](ryft_core::Operation) contract determines `Self::Type`, the type of its input and
/// output descriptors. For example, an array operation receives [`ArrayType`](ryft_core::ArrayType) descriptors, and
/// a first-class dimension operation receives [`DimensionType`](ryft_core::DimensionType) descriptors. `O` is the
/// enclosing program's operation family, which [`LoweringContext`] uses to lower attached regions. Both kinds of
/// operation can be lowered inside a program whose family uses [`Type`].
///
/// Families such as [`ArrayOperation`](ryft_core::ArrayOperation) and [`Operation`](crate::Operation) implement this
/// trait by dispatching each variant to its payload through
/// [`lower_operation_variants`](crate::lower_operation_variants), which also handles projected and mixed members.
/// Downstream families that meet the bounds of [`ProgramLoweringOperation`] can lower whole programs through
/// [`ProgramLoweringExtension`](crate::ProgramLoweringExtension).
///
/// Operations lower attached regions through methods such as [`LoweringContext::lower_region_inline`]. This keeps the
/// bounds of a family's lowering implementation from depending recursively on its own lowering rules.
pub trait LowerableOperation: CoreOperation {
    /// Lowers this operation to one or more StableHLO operations emitted into the block of `lowering_context`,
    /// returning one MLIR value per output.
    ///
    /// # Parameters
    ///
    ///   - `lowering_context`: Lowering state of the instruction applying this operation, with access to attached
    ///     regions of the enclosing program's operation family, `O`.
    ///   - `input_values`: Lowered MLIR values of the instruction inputs, one per input.
    ///   - `input_types`: Declared types of the instruction inputs, in input order.
    ///   - `output_types`: Declared types of the instruction outputs, in output order.
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        lowering_context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[Self::Type],
        output_types: &[Self::Type],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error>;
}

/// Operations whose own type universe is a member universe of an enclosing operation family that lowers them at the
/// family's parent universe `T` (e.g., [`ZeroOperation<ArrayType>`](ryft_core::ZeroOperation) stored in a [`Type`]
/// family receives first-class dimension inputs that size its dynamic output axes). This is the lowering counterpart
/// of [`MemberOperation`](ryft_core::MemberOperation), and families dispatch their mixed member variants to it through
/// [`lower_operation_variants`](crate::lower_operation_variants).
pub trait MemberLowerableOperation<T: CoreType>: CoreOperation {
    /// Lowers this operation, applied by an instruction of the parent universe `T`, to one or more StableHLO operations
    /// emitted into the block of `lowering_context`, returning one MLIR value per output.
    ///
    /// # Parameters
    ///
    ///   - `lowering_context`: Lowering state of the instruction applying this operation.
    ///   - `input_values`: Lowered MLIR values of the instruction inputs, one per input.
    ///   - `input_types`: Declared parent-universe types of the instruction inputs, in input order.
    ///   - `output_types`: Declared parent-universe types of the instruction outputs, in output order.
    fn lower_in_parent<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        lowering_context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[T],
        output_types: &[T],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error>;
}

/// Enclosing operation families for programs lowered by [`ProgramLoweringExtension`](crate::ProgramLoweringExtension).
/// This is the bound on `O` in [`LowerableOperation::lower`]. The family lowers instructions at [`Type`] and exposes
/// its payloads through [`OperationPayloadProjection`] so that lowering passes can recognize operations in the family,
/// for example when deduplicating calls or deciding which regions to emit. Calls of named composites are recognized
/// through [`NamedCompositeOperation`], because their payloads name the family that holds them.
///
/// The blanket implementation covers every type that meets these bounds, including downstream operation families.
/// A downstream family that holds another family in a variant (e.g., one that wraps [`Operation`](crate::Operation))
/// must declare `#[ryft(family)]` on that variant, so that payload projection and [`NamedCompositeOperation`] reach
/// the operations of the nested family. Lowering passes would otherwise not see its calls and named composites.
pub trait ProgramLoweringOperation:
    LowerableOperation<Type = Type> + OperationPayloadProjection + NamedCompositeOperation
{
    /// Returns whether lowering skips the bodies of this operation's attached regions on `target_platform`. A scan with
    /// zero iterations omits its body on every platform, though lowering still reads the body interface to type the
    /// results. A call of a named composite omits its body when a backend implementation replaces it for its key and
    /// boundary types, which is the selection that the lowering of the call makes as well. Only that lookup evaluates
    /// `boundary_types`, which returns the input types followed by the output types. Staged lowering and eager dispatch
    /// use this decision to skip captures and placements in omitted regions.
    fn omits_regions(
        &self,
        target_platform: Option<&str>,
        boundary_types: impl FnOnce() -> (Vec<Type>, Vec<Type>),
    ) -> bool {
        if self.projected_payload::<ScanOperation<Type>>().is_some_and(ScanOperation::has_zero_iterations) {
            return true;
        }

        let Some(key) = self.composite_key() else {
            return false;
        };

        let (input_types, output_types) = boundary_types();
        NamedCompositeImplementation::select(key, &input_types, &output_types, target_platform).is_some()
    }
}

impl<O: LowerableOperation<Type = Type> + OperationPayloadProjection + NamedCompositeOperation> ProgramLoweringOperation
    for O
{
}

// TODO(eaplatanios): Review from here onwards.

/// Lowers a payload that a family stores as a projected member of universe `U` by projecting the instruction's
/// parent-universe types to `U` before delegating to the payload's [`LowerableOperation`] implementation. This function
/// supports the expansion of [`lower_operation_variants`].
#[doc(hidden)]
pub fn lower_projected_operation<'b, 'c: 'b, 't: 'c, U, T, P, O: ProgramLoweringOperation>(
    lowering_context: &mut LoweringContext<'b, 'c, 't, O>,
    operation: &P,
    input_values: &[ValueRef<'b, 'c, 't>],
    input_types: &[T],
    output_types: &[T],
) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error>
where
    U: CoreType,
    P: LowerableOperation<Type = U>,
    for<'o> &'o U: TryFrom<&'o T, Error: Into<ProgramError>>,
{
    let input_types = input_types
        .iter()
        .map(|r#type| <&U>::try_from(r#type).cloned().map_err(Into::<ProgramError>::into))
        .collect::<Result<Vec<_>, ProgramError>>()?;
    let output_types = output_types
        .iter()
        .map(|r#type| <&U>::try_from(r#type).cloned().map_err(Into::<ProgramError>::into))
        .collect::<Result<Vec<_>, ProgramError>>()?;
    operation.lower(lowering_context, input_values, input_types.as_slice(), output_types.as_slice())
}

/// Dispatches [`LowerableOperation::lower`] for an operation family to the payload of its active variant.
///
/// The macro takes the family value, the family's type name, the [`LoweringContext`], the lowered input values, and the
/// input and output types, followed by every variant of the family with the way its payload lowers:
///
///   - A bare variant lowers its payload at the family's own type universe.
///   - `projected(U)` first projects the instruction types to the member universe `U` (e.g., an `Array` variant that
///     stores an [`ArrayOperation`](ryft_core::ArrayOperation) in a [`Type`] family).
///   - `member` lowers a payload of a member universe at the family's universe through [`MemberLowerableOperation`].
///   - `boxed` lowers a boxed payload at the family's universe.
///
/// The generated `match` is exhaustive, so adding a variant to a family fails to compile until the family states how
/// that variant lowers.
///
/// # Example
///
/// A downstream family that extends [`Operation`](crate::Operation) with its own payload:
///
/// ```ignore
/// impl LowerableOperation for MyOperation {
///     fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
///         &self,
///         lowering_context: &mut LoweringContext<'b, 'c, 't, O>,
///         input_values: &[ValueRef<'b, 'c, 't>],
///         input_types: &[Type],
///         output_types: &[Type],
///     ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
///         ryft_xla::lower_operation_variants!(
///             self, MyOperation, lowering_context, input_values, input_types, output_types;
///             Xla, Custom,
///         )
///     }
/// }
/// ```
#[macro_export]
macro_rules! lower_operation_variants {
    // Public form: `lower_operation_variants!(operation, Family, lowering_context, inputs, input_types, output_types; ...)`.
    (
        $operation:expr, $family:ident, $lowering_context:expr, $inputs:expr, $input_types:expr, $output_types:expr;
        $($variant:ident $(=> $kind:ident $(($universe:ty))?)?),* $(,)?
    ) => {
        match $operation {
            $(
                $family::$variant(operation) => $crate::lower_operation_variants!(
                    @arm operation, $lowering_context, $inputs, $input_types, $output_types $(, $kind $(($universe))?)?
                ),
            )*
        }
    };
    // Payload lowered at the family's universe.
    (@arm $payload:ident, $lowering_context:expr, $inputs:expr, $input_types:expr, $output_types:expr) => {
        $crate::LowerableOperation::lower($payload, $lowering_context, $inputs, $input_types, $output_types)
    };
    // Projected member payload lowered at its own universe.
    (@arm $payload:ident, $lowering_context:expr, $inputs:expr, $input_types:expr, $output_types:expr, projected($universe:ty)) => {
        $crate::lowering::lower_projected_operation::<$universe, _, _, _>(
            $lowering_context,
            $payload,
            $inputs,
            $input_types,
            $output_types,
        )
    };
    // Mixed member payload lowered at the family's universe.
    (@arm $payload:ident, $lowering_context:expr, $inputs:expr, $input_types:expr, $output_types:expr, member) => {
        $crate::MemberLowerableOperation::lower_in_parent(
            $payload,
            $lowering_context,
            $inputs,
            $input_types,
            $output_types,
        )
    };
    // Boxed payload lowered at the family's universe.
    (@arm $payload:ident, $lowering_context:expr, $inputs:expr, $input_types:expr, $output_types:expr, boxed) => {
        $crate::LowerableOperation::lower(
            $payload.as_ref(),
            $lowering_context,
            $inputs,
            $input_types,
            $output_types,
        )
    };
}

#[cfg(test)]
mod tests {
    use std::any::{Any, TypeId};

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        ArrayType, CompositeKey, DataType, ErasedOperation, Placeholder, ProgramBuilder, RegionInterface, TypeError,
    };

    use crate::lowering::programs::{ProgramLoweringExtension, ProgramLoweringOptions};
    use crate::{Constant, Operation};

    use super::*;

    /// Operation family whose operations borrow their configuration, which lowering admits for any lifetime of the
    /// borrow. Each operation returns the inputs at the positions that its configuration lists.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    struct BorrowingOperation<'p> {
        positions: &'p [usize],
    }

    impl CoreOperation for BorrowingOperation<'_> {
        type Type = Type;

        fn name(&self) -> &'static str {
            "borrowing"
        }

        fn infer_output_types(
            &self,
            input_types: &[Type],
            region_interfaces: &[RegionInterface<Type>],
        ) -> Result<Vec<Type>, TypeError> {
            let _ = region_interfaces;
            Ok(self.positions.iter().map(|position| input_types[*position].clone()).collect())
        }
    }

    impl OperationPayloadProjection for BorrowingOperation<'_> {
        fn project_payload(&self, payload: TypeId) -> Option<&dyn Any> {
            let _ = payload;
            None
        }

        fn from_payload(payload: ErasedOperation) -> Result<Self, ErasedOperation> {
            Err(payload)
        }
    }

    impl NamedCompositeOperation for BorrowingOperation<'_> {
        fn composite_key(&self) -> Option<&CompositeKey> {
            None
        }
    }

    impl LowerableOperation for BorrowingOperation<'_> {
        fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
            &self,
            lowering_context: &mut LoweringContext<'b, 'c, 't, O>,
            input_values: &[ValueRef<'b, 'c, 't>],
            input_types: &[Type],
            output_types: &[Type],
        ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
            let _ = (lowering_context, input_types, output_types);
            Ok(self.positions.iter().map(|position| input_values[*position]).collect())
        }
    }

    #[test]
    fn test_lowerable_operation_family_admits_families_that_borrow() {
        // A family whose operations borrow their configuration is a family that lowering lowers,
        // because what lowering must know of the calls of a family it derives from the regions at hand (refer to
        // `RegionLoweringExtension::unread_lifted_captures`) rather than retaining it with a program that lives
        // for as long as the whole process does.
        let r#type = ArrayType::new_static(DataType::F32, [3]);
        let positions = vec![1, 0];
        let mut builder = ProgramBuilder::<Constant, BorrowingOperation<'_>>::new();
        let first = builder.add_input(r#type.clone().into());
        let second = builder.add_input(r#type.clone().into());
        let operation = BorrowingOperation { positions: &positions };
        let outputs = builder.add_instruction(operation, Vec::new(), vec![first, second], None).unwrap().to_vec();
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder; 2], vec![Placeholder; 2]);
        let types = vec![r#type.clone(), r#type];
        let module = program
            .unwrap()
            .to_rendered_mlir(
                "main",
                &ProgramLoweringOptions::new()
                    .without_pruning()
                    .with_input_types(&types)
                    .with_output_types(&types)
                    .without_boundary_shardings(),
            )
            .unwrap();
        assert_eq!(
            module,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<3xf32>, %arg1: tensor<3xf32>) -> (tensor<3xf32>, tensor<3xf32>) {
                    return %arg1, %arg0 : tensor<3xf32>, tensor<3xf32>
                  }
                }
            "},
        );
    }

    #[test]
    fn test_program_lowering_operation_omits_regions() {
        // A scan can decide whether it emits its body from the iteration count alone.
        let boundary_types = || panic!("a scan queried its boundary types");
        assert!(Operation::<Constant>::Scan(ScanOperation::new(1, 0)).omits_regions(None, boundary_types));
        assert!(!Operation::<Constant>::Scan(ScanOperation::new(1, 1)).omits_regions(None, boundary_types));
    }
}
