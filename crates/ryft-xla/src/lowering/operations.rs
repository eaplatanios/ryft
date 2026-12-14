use ryft_core::{
    NamedCompositeOperation, Operation as CoreOperation, OperationPayloadProjection, ScanOperation, Type as CoreType,
};
use ryft_mlir::ValueRef;

use crate::lowering::contexts::LoweringContext;
use crate::lowering::rules::{CompositeReplacement, LoweringRules};
use crate::{Error, Type};

/// Operations that can be lowered to StableHLO for XLA compilation. In [`Self::lower`], `Self` is the operation being
/// lowered. Its [`CoreOperation`](ryft_core::Operation) contract determines `Self::Type`, the type of its input and
/// output descriptors. For example, an array operation receives [`ArrayType`](ryft_core::ArrayType) descriptors, and
/// a first-class dimension operation receives [`DimensionType`](ryft_core::DimensionType) descriptors. `O` is the
/// enclosing program's operation family, which [`LoweringContext`] uses to lower attached regions. Both kinds of
/// operation can be lowered inside a program whose family uses [`Type`].
///
/// Operation families implement this trait by matching each variant and calling the payload's lowering rule.
/// A family projects the input and output types for a payload that operates on a single member type. For a payload
/// with a mixed signature, the family passes its own types to [`MemberLowerableOperation::lower_in_parent`].
/// Downstream families that meet the bounds of [`ProgramLoweringOperation`] can lower whole programs through
/// [`ProgramLoweringExtension`](crate::ProgramLoweringExtension).
///
/// Operations lower attached regions through methods such as [`LoweringContext::lower_region_inline`]. This keeps the
/// bounds of a family's lowering implementation from depending recursively on its own lowering rules.
///
/// # Example
///
/// A downstream crate lowers an operation of its own by holding it in a family next to the operations of this backend,
/// which the family declares as a nested family:
///
/// ```rust
/// # use ryft_core::{
/// #     AddOperation, ArrayType, DataType, Operation as CoreOperation, Placeholder, ProgramBuilder, RegionInterface,
/// #     TypeError,
/// # };
/// # use ryft_mlir::dialects::stable_hlo;
/// # use ryft_mlir::{Block, Operation as MlirOperation, Value as MlirValue, ValueRef};
/// # use ryft_xla::{
/// #     Constant, Error, LowerableOperation, LoweringContext, LoweringOptions, Operation, ProgramLoweringExtension,
/// #     ProgramLoweringOperation, Type,
/// # };
///
/// /// Operation that doubles its input.
/// #[derive(Clone, Debug, PartialEq, Eq, Hash)]
/// struct TwiceOperation;
///
/// impl CoreOperation for TwiceOperation {
///     type Type = Type;
///
///     fn name(&self) -> &'static str {
///         "twice"
///     }
///
///     fn infer_output_types(
///         &self,
///         input_types: &[Type],
///         region_interfaces: &[RegionInterface<Type>],
///     ) -> Result<Vec<Type>, TypeError> {
///         let _ = region_interfaces;
///         Ok(input_types.to_vec())
///     }
/// }
///
/// impl LowerableOperation for TwiceOperation {
///     fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
///         &self,
///         context: &mut LoweringContext<'b, 'c, 't, O>,
///         input_values: &[ValueRef<'b, 'c, 't>],
///         input_types: &[Type],
///         output_types: &[Type],
///     ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
///         let _ = (input_types, output_types);
///         let add = stable_hlo::add(input_values[0], input_values[0], context.location())?;
///         let add = context.block().append_operation(add)?;
///         Ok(vec![add.result(0).unwrap().as_ref()])
///     }
/// }
///
/// /// Operation family that holds the operations of this backend and [`TwiceOperation`].
/// #[derive(Clone, Debug, ryft_macros::Operation)]
/// #[ryft(crate = "ryft_core", type(Type), constant(Constant))]
/// enum ExtendedOperation {
///     #[ryft(family)]
///     Xla(Box<Operation>),
///     Twice(TwiceOperation),
/// }
///
/// impl LowerableOperation for ExtendedOperation {
///     fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
///         &self,
///         context: &mut LoweringContext<'b, 'c, 't, O>,
///         input_values: &[ValueRef<'b, 'c, 't>],
///         input_types: &[Type],
///         output_types: &[Type],
///     ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
///         match self {
///             Self::Xla(operation) => operation.lower(context, input_values, input_types, output_types),
///             Self::Twice(operation) => operation.lower(context, input_values, input_types, output_types),
///         }
///     }
/// }
///
/// // The program computes `twice(x) + x`.
/// let mut builder = ProgramBuilder::<Constant, ExtendedOperation>::new();
/// let input = builder.add_input(ArrayType::new_static(DataType::F32, [3]).into());
/// let twice = ExtendedOperation::Twice(TwiceOperation);
/// let doubled = builder.add_instruction(twice, Vec::new(), vec![input], None)?[0];
/// let add = ExtendedOperation::Xla(Box::new(Operation::from(AddOperation::<ArrayType>::new())));
/// let sum = builder.add_instruction(add, Vec::new(), vec![doubled, input], None)?[0];
/// let program = builder.build::<Vec<Constant>, Vec<Constant>>(vec![sum], vec![Placeholder], vec![Placeholder])?;
/// assert_eq!(
///     program.to_rendered_mlir("main", &LoweringOptions::new())?,
///     "module {\n  \
///        func.func @main(%arg0: tensor<3xf32>) -> tensor<3xf32> {\n    \
///          %0 = stablehlo.add %arg0, %arg0 : tensor<3xf32>\n    \
///          %1 = stablehlo.add %0, %arg0 : tensor<3xf32>\n    \
///          return %1 : tensor<3xf32>\n  \
///        }\n\
///      }\n",
/// );
///
/// # Ok::<(), Error>(())
/// ```
pub trait LowerableOperation: CoreOperation {
    /// Lowers this operation to one or more StableHLO operations emitted into the block of `context`, returning one
    /// MLIR value per output.
    ///
    /// # Parameters
    ///
    ///   - `context`: Lowering state of the instruction applying this operation, with access to attached
    ///     regions of the enclosing program's operation family, `O`.
    ///   - `input_values`: Lowered MLIR values of the instruction inputs, one per input.
    ///   - `input_types`: Declared types of the instruction inputs, in input order.
    ///   - `output_types`: Declared types of the instruction outputs, in output order.
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[Self::Type],
        output_types: &[Self::Type],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error>;
}

/// Operations whose own type universe is a member universe of an enclosing operation family that lowers them at the
/// family's parent universe `T` (e.g., [`ZeroOperation<ArrayType>`](ryft_core::ZeroOperation) stored in a [`Type`]
/// family receives first-class dimension inputs that size its dynamic output axes). This is the lowering counterpart
/// of [`MemberOperation`](ryft_core::MemberOperation). Families call [`Self::lower_in_parent`] for mixed members.
pub trait MemberLowerableOperation<T: CoreType>: CoreOperation {
    /// Lowers this operation, applied by an instruction of the parent universe `T`, to one or more StableHLO operations
    /// emitted into the block of `context`, returning one MLIR value per output.
    ///
    /// # Parameters
    ///
    ///   - `context`: Lowering state of the instruction applying this operation.
    ///   - `input_values`: Lowered MLIR values of the instruction inputs, one per input.
    ///   - `input_types`: Declared parent-universe types of the instruction inputs, in input order.
    ///   - `output_types`: Declared parent-universe types of the instruction outputs, in output order.
    fn lower_in_parent<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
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
    /// results. A scan that has a lowering rule in `rules` omits nothing, because that rule may enter the body even
    /// when the built-in scan lowering would skip it. A call of a named composite omits its body when a backend
    /// implementation replaces it for its key and boundary types, which is the selection that the lowering of the call
    /// makes as well. Only that lookup evaluates `boundary_types`, which returns the input types followed by the output
    /// types. Staged lowering and eager dispatch use this decision to skip captures and placements in omitted regions.
    fn omits_regions(
        &self,
        target_platform: Option<&str>,
        rules: &LoweringRules,
        boundary_types: impl FnOnce() -> (Vec<Type>, Vec<Type>),
    ) -> bool {
        if self.projected_payload::<ScanOperation<Type>>().is_some_and(ScanOperation::has_zero_iterations) {
            return rules.get(self.name()).is_none();
        }

        let Some(key) = self.composite_key() else {
            return false;
        };

        // A call that requires an implementation that is unavailable for it counts as replaced, because the lowering of
        // the call reports that error instead of lowering its body.
        let (input_types, output_types) = boundary_types();
        !matches!(
            rules.named_composite_replacement(key, &input_types, &output_types, target_platform),
            Ok(CompositeReplacement::None),
        )
    }
}

impl<O: LowerableOperation<Type = Type> + OperationPayloadProjection + NamedCompositeOperation> ProgramLoweringOperation
    for O
{
}

#[cfg(test)]
pub(crate) mod tests {
    use std::any::{Any, TypeId};
    use std::collections::HashMap;
    use std::sync::Arc;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        AddOperation, ArrayType, CompositeKey, DataType, EagerContext, ErasedOperation, FlatProgram, LogicalMesh,
        MeshAxis, MeshAxisType, MulOperation, Placeholder, ProgramBuilder, ProgramError, RegionInterface,
        SCAN_OPERATION_NAME, Sharding, TypeError,
    };
    use ryft_mlir::dialects::stable_hlo;
    use ryft_mlir::{AttributeRef, Block, Operation as MlirOperation, StringRef, Value as MlirValue};

    use crate::lowering::contexts::NamedCompositionKey;
    use crate::lowering::programs::{LoweringOptions, ProgramLoweringExtension};
    use crate::lowering::rules::tests::DefaultLoweringRule;
    use crate::lowering::tests::test_vector_type;
    use crate::{Constant, Operation};

    use super::*;

    /// Operation of a downstream family that doubles its input, which the operation family of this backend does not
    /// hold.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub(crate) struct TwiceOperation;

    impl CoreOperation for TwiceOperation {
        type Type = Type;

        fn name(&self) -> &'static str {
            "twice"
        }

        fn infer_output_types(
            &self,
            input_types: &[Type],
            region_interfaces: &[RegionInterface<Type>],
        ) -> Result<Vec<Type>, TypeError> {
            let _ = region_interfaces;
            Ok(input_types.to_vec())
        }
    }

    impl LowerableOperation for TwiceOperation {
        fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
            &self,
            context: &mut LoweringContext<'b, 'c, 't, O>,
            input_values: &[ValueRef<'b, 'c, 't>],
            input_types: &[Type],
            output_types: &[Type],
        ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
            let _ = (input_types, output_types);
            let add = stable_hlo::add(input_values[0], input_values[0], context.location())?;
            let add = context.block().append_operation(add)?;
            Ok(vec![add.result(0).unwrap().as_ref()])
        }
    }

    /// Operation of a downstream family that squares its input and lowers to a `stablehlo.composite` named
    /// `downstream.square`, whose decomposition it requests from the module that it is lowered into.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub(crate) struct SquareOperation;

    impl CoreOperation for SquareOperation {
        type Type = Type;

        fn name(&self) -> &'static str {
            "square"
        }

        fn infer_output_types(
            &self,
            input_types: &[Type],
            region_interfaces: &[RegionInterface<Type>],
        ) -> Result<Vec<Type>, TypeError> {
            let _ = region_interfaces;
            Ok(input_types.to_vec())
        }
    }

    impl LowerableOperation for SquareOperation {
        fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
            &self,
            context: &mut LoweringContext<'b, 'c, 't, O>,
            input_values: &[ValueRef<'b, 'c, 't>],
            input_types: &[Type],
            output_types: &[Type],
        ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
            let _ = output_types;
            let Type::Array(array_type) = &input_types[0] else {
                return Err(ProgramError::InvalidArgument { message: "`square` expects an array".to_string() }.into());
            };
            let composite = CompositeKey::new("downstream.square", 1);
            let key = NamedCompositionKey::new(composite, vec![array_type.clone()], vec![array_type.clone()]);
            let symbol = context.require_function(key, "downstream.square", || {
                let mut builder = ProgramBuilder::<Constant, Operation>::new();
                let input = builder.add_input(input_types[0].clone());
                let multiply = Operation::from(MulOperation::<ArrayType>::new());
                let output = builder.add_instruction(multiply, Vec::new(), vec![input, input], None)?[0];
                Ok(builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?)
            })?;
            let result_type = context.lower_tensor_type(array_type)?;
            let composite = context.block().append_operation(stable_hlo::composite(
                "downstream.square",
                1,
                None::<&HashMap<StringRef, AttributeRef>>,
                &[input_values[0]],
                symbol.as_ref(),
                Vec::new(),
                &[result_type],
                context.location(),
            )?)?;
            Ok(vec![composite.result(0).unwrap().as_ref()])
        }
    }

    /// Identity of a downstream family that shares the diagnostic name of the built-in scan.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub(crate) struct IdentityOperation;

    impl CoreOperation for IdentityOperation {
        type Type = Type;

        fn name(&self) -> &'static str {
            SCAN_OPERATION_NAME
        }

        fn infer_output_types(
            &self,
            input_types: &[Type],
            region_interfaces: &[RegionInterface<Type>],
        ) -> Result<Vec<Type>, TypeError> {
            let _ = region_interfaces;
            Ok(input_types.to_vec())
        }
    }

    impl LowerableOperation for IdentityOperation {
        fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
            &self,
            context: &mut LoweringContext<'b, 'c, 't, O>,
            input_values: &[ValueRef<'b, 'c, 't>],
            input_types: &[Type],
            output_types: &[Type],
        ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
            let _ = (context, input_types, output_types);
            Ok(input_values.to_vec())
        }
    }

    /// Downstream operation family that holds the operations of this backend in a nested family, next to operations
    /// of its own.
    #[derive(Clone, Debug, ryft_macros::Operation)]
    #[ryft(crate = "ryft_core", type(Type), constant(Constant))]
    pub(crate) enum ExtendedOperation {
        #[ryft(family)]
        Xla(Box<Operation>),
        Twice(TwiceOperation),
        Square(SquareOperation),
        Identity(IdentityOperation),
    }

    impl LowerableOperation for ExtendedOperation {
        fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
            &self,
            context: &mut LoweringContext<'b, 'c, 't, O>,
            input_values: &[ValueRef<'b, 'c, 't>],
            input_types: &[Type],
            output_types: &[Type],
        ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
            match self {
                Self::Xla(operation) => operation.lower(context, input_values, input_types, output_types),
                Self::Twice(operation) => operation.lower(context, input_values, input_types, output_types),
                Self::Square(operation) => operation.lower(context, input_values, input_types, output_types),
                Self::Identity(operation) => operation.lower(context, input_values, input_types, output_types),
            }
        }
    }

    /// Returns the program `f(x) = twice(x) + x` over [`ExtendedOperation`], whose input is an `f32` vector of
    /// three elements.
    pub(crate) fn twice_plus_input_program() -> FlatProgram<EagerContext<Constant, ExtendedOperation>> {
        let mut builder = ProgramBuilder::<Constant, ExtendedOperation>::new();
        let input = builder.add_input(test_vector_type(3).into());
        let twice = ExtendedOperation::Twice(TwiceOperation);
        let doubled = builder.add_instruction(twice, Vec::new(), vec![input], None).unwrap()[0];
        let add = ExtendedOperation::Xla(Box::new(Operation::from(AddOperation::<ArrayType>::new())));
        let sum = builder.add_instruction(add, Vec::new(), vec![doubled, input], None).unwrap()[0];
        builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![sum], vec![Placeholder], vec![Placeholder])
            .unwrap()
    }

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
            context: &mut LoweringContext<'b, 'c, 't, O>,
            input_values: &[ValueRef<'b, 'c, 't>],
            input_types: &[Type],
            output_types: &[Type],
        ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
            let _ = (context, input_types, output_types);
            Ok(self.positions.iter().map(|position| input_values[*position]).collect())
        }
    }

    #[test]
    fn test_lowerable_operation_lower() {
        // A downstream family lowers the operations of its own next to those of this backend, which it holds in a
        // nested family.
        assert_eq!(
            twice_plus_input_program().to_rendered_mlir("main", &LoweringOptions::new()).unwrap(),
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<3xf32>) -> tensor<3xf32> {
                    %0 = stablehlo.add %arg0, %arg0 : tensor<3xf32>
                    %1 = stablehlo.add %0, %arg0 : tensor<3xf32>
                    return %1 : tensor<3xf32>
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lowerable_operation_lower_ignores_names_shared_with_built_in_operations() {
        // The pending sum on the explicit axis may pass through an identity on a mixed mesh. The operation shares
        // its diagnostic name with the built-in scan, whose region boundary would reject this input.
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("e", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("a", 2, MeshAxisType::Auto).unwrap(),
        ])
        .unwrap();
        let sharding = Sharding::replicated(mesh, 0).with_unreduced_axes(["e"]).unwrap();
        let input_type = ArrayType::scalar(DataType::F32).with_sharding(sharding).unwrap();
        let mut builder = ProgramBuilder::<Constant, ExtendedOperation>::new();
        let input = builder.add_input(input_type.into());
        let identity = ExtendedOperation::Identity(IdentityOperation);
        let output = builder.add_instruction(identity, Vec::new(), vec![input], None).unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert_eq!(
            program.to_rendered_mlir("main", &LoweringOptions::new().without_pruning()).unwrap(),
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["e"=2, "a"=2]>
                  func.func @main(%arg0: tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, [], unreduced={"e"}>}) -> (tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, [], unreduced={"e"}>}) {
                    %0 = sdy.sharding_constraint %arg0 <@mesh, [], unreduced={"e"}> : tensor<f32>
                    return %0 : tensor<f32>
                  }
                }
            "#},
        );
    }

    #[test]
    fn test_lowerable_operation_family_admits_families_that_borrow() {
        // A family whose operations borrow their configuration is a family that lowering lowers, because what lowering
        // must know of the calls of a family it derives from the regions at hand rather than retaining it with a
        // program that lives for as long as the whole process does.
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
                &LoweringOptions::new()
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
        assert!(Operation::<Constant>::Scan(ScanOperation::new(1, 0)).omits_regions(
            None,
            LoweringRules::builtin(),
            boundary_types
        ));
        assert!(!Operation::<Constant>::Scan(ScanOperation::new(1, 1)).omits_regions(
            None,
            LoweringRules::builtin(),
            boundary_types
        ));

        // A lowering rule registered for the scan may enter the body of a scan with zero iterations.
        let rules = LoweringRules::default().with_rule(SCAN_OPERATION_NAME.to_string(), Arc::new(DefaultLoweringRule));
        assert!(!Operation::<Constant>::Scan(ScanOperation::new(1, 0)).omits_regions(None, &rules, boundary_types));
    }
}
