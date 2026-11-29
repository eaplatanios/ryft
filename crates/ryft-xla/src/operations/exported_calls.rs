//! Calls of exported functions inside traces, which are the Ryft analogue of calling a deserialized
//! [`jax.export.Exported`](https://docs.jax.dev/en/latest/export/export.html) function inside another function.
//!
//! [`ExportedFunction::call`](crate::ExportedFunction::call) binds an [`ExportedCallOperation`] in the context of its
//! inputs, so an exported function runs eagerly on the arrays of a [`Session`](crate::Session), is staged into a
//! function that a session compiles, and composes with the transforms that this module supports. The operation carries
//! the [`ExportedFunction`](crate::ExportedFunction) itself, and its lowering imports the StableHLO module of that
//! function into the module of the caller, as JAX merges the module of an exported function into the module of its
//! caller:
//!
//!   - Each function of the exported module becomes a private function of the module of the caller, whose symbol
//!     lowering derives from the digest of the exported function, and the entry function `main` of the exported module
//!     is validated against the contract of the exported function before it is imported. The mesh of the exported
//!     module is not imported, because the shardings of its functions refer to the mesh of the caller, which must have
//!     the topology of the logical mesh of the exported function.
//!   - The call passes the hidden inputs of the exported function as constants of the module of the caller, followed by
//!     the public inputs that the exported module reads, the ordered I/O token of the caller when the exported function
//!     has ordered effects, and the index of the platform that the caller is lowered for when the exported function was
//!     exported for several platforms. When Shardy partitions the exported module, the inputs and the outputs of the
//!     call are constrained to the shardings that the exported function records, as JAX constrains them.
//!   - The ordered I/O token that the call returns becomes the ordered I/O token of the caller, so the ordered effects
//!     of the exported function stay in program order with those of the caller.
//!
//! An eager call lowers and compiles the one instruction program of the call like any other eager operation.
//!
//! # Transforms
//!
//! An exported function is opaque, so the operation has only the rules that hold for any function. Partial evaluation
//! folds a call whose inputs are all known when its parent can execute it and residualizes it otherwise, batching binds
//! a call whose inputs are all replicated unchanged and rejects a mapped input, and forward mode replays a call whose
//! tangents are all zero and rejects a live tangent, as JAX rejects the batching and the forward mode differentiation
//! of an exported function. The operation is not linear, so it has no transposition rule. Reverse mode differentiation
//! is supported for the functions that were exported with a positive VJP order, because
//! [`ExportedFunction::call`](crate::ExportedFunction::call) then binds the operation inside a
//! [`composite`](ryft_core::composite) whose reverse mode rule calls the exported VJP, as JAX wraps such calls in a
//! `custom_vjp`.
//!
//! # Limitations
//!
//! A call cannot appear inside a manual region (e.g., the body of a `shard_map`), because the exported module is
//! partitioned over the whole mesh, and an exported function with bounded dynamic shapes cannot be called. The hidden
//! inputs of an exported function become constants of the module of the caller, so they are repeated in that module
//! as literals of their full arrays rather than uploaded once, as loading uploads them. The assertions of an exported
//! function are ordered among themselves but not with the assertions of the caller. A module that Shardy partitions
//! can only be called from a module that Shardy partitions too, which lowering does not check, so such a call from a
//! plugin without Shardy fails when the caller is compiled. A function exported with a positive VJP order is called
//! through a composite, whose interaction with the ordered effects of the function is not verified.

use std::borrow::Cow;
use std::hash::{Hash, Hasher};
use std::rc::Rc;
use std::sync::Arc;

use ryft_core::macros::{check_count, impl_differentiable_operation, impl_reference_dischargeable_operation};
use ryft_core::{
    ArrayIrBatch, ArrayIrBatchingPolicy, ArrayType, BatchableOperation, BatchingContext, BatchingDriver, BatchingError,
    Context, DataType, DifferentiationDual, Domain, EffectClass, EffectClasses, Effects, InterpretableOperation,
    InterpretationDriver, Operation as CoreOperation, OperationFormatter, PartiallyEvaluatableOperation, ProgramError,
    RegionInterface, Type as CoreType, TypeError, TypeIdentityRenaming,
};
use ryft_mlir::dialects::func;
use ryft_mlir::{
    Block, Context as MlirContext, DialectHandle, LocationRef, Operation as MlirOperation, SymbolTable,
    SymbolVisibility, Type as MlirType, TypeAndAttributes, Value as MlirValue, ValueAndAttributes, ValueRef,
};

use crate::lowering::contexts::{PrivateFunctionBody, PrivateFunctionProgram, ProgramLoweringContext};
use crate::lowering::values::ArrayLiteralLoweringExtension;
use crate::{
    ArrayTypeLoweringExtension, Error, ExportError, ExportedFunction, LowerableOperation, LoweringContext,
    LoweringError, OpenDimensions, ProgramLoweringOperation, Type,
};

/// Name of the [`ExportedCallOperation`].
pub const EXPORTED_CALL_OPERATION_NAME: &str = "exported_call";

/// Symbol from which lowering derives the symbols of the private functions that it imports from exported modules.
const EXPORTED_FUNCTION_SYMBOL: &str = "exported";

/// Call of an [`ExportedFunction`] inside a trace, which [`ExportedFunction::call`] binds (refer to the
/// [module documentation](self) for its lowering, its transforms, and its limitations).
///
/// The call takes the public inputs of the exported function, each of which must have the data type and the static
/// shape of the corresponding exported input type, and it returns values of the exported output types. Its effects are
/// those that the exported function records. Two calls are equal, and hash equally, when the SHA-256 digests of the
/// records of their exported functions are equal, and these records include the digests of the modules and of the
/// hidden inputs of the functions.
#[derive(Clone, Debug)]
pub struct ExportedCallOperation {
    /// Exported function that this operation calls.
    function: Arc<ExportedFunction>,

    /// SHA-256 digest of the record of [`Self::function`], which identifies it.
    digest: [u8; 32],
}

impl ExportedCallOperation {
    /// Creates a call of `function`.
    ///
    /// # Errors
    ///
    /// Returns [`ExportError::UnsupportedDynamicCall`] when `function` has bounded dynamic shapes, and the errors of
    /// computing the digest of its record.
    pub fn new(function: Arc<ExportedFunction>) -> Result<Self, Error> {
        // TODO(eaplatanios): Support callees with bounded dynamic shapes, which needs the extent scalars of the
        // boundary of the callee to be computed from, and returned into, the dimensions of the caller.
        if function
            .logical_input_types()
            .iter()
            .chain(function.output_types())
            .any(|r#type| r#type.static_shape().is_none())
        {
            return Err(ExportError::UnsupportedDynamicCall.into());
        }
        let digest = function.record_digest()?;
        Ok(Self { function, digest })
    }

    /// Returns the exported function that this operation calls.
    #[inline]
    pub fn function(&self) -> &ExportedFunction {
        &self.function
    }
}

impl PartialEq for ExportedCallOperation {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.digest == other.digest
    }
}

impl Eq for ExportedCallOperation {}

impl Hash for ExportedCallOperation {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.digest.hash(state);
    }
}

impl std::fmt::Display for ExportedCallOperation {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.render(formatter, 0)
    }
}

impl CoreOperation for ExportedCallOperation {
    type Type = Type;

    #[inline]
    fn name(&self) -> &'static str {
        EXPORTED_CALL_OPERATION_NAME
    }

    fn infer_output_types(
        &self,
        input_types: &[Type],
        region_interfaces: &[RegionInterface<Type>],
    ) -> Result<Vec<Type>, TypeError> {
        check_count!("region", region_interfaces, 0, TypeError);
        let exported_input_types = self.function.input_types();
        if input_types.len() != exported_input_types.len() {
            return Err(TypeError::invalid(format!(
                "`{EXPORTED_CALL_OPERATION_NAME}` takes {} input(s), but it received {}",
                exported_input_types.len(),
                input_types.len(),
            )));
        }
        for (index, (input_type, exported_type)) in input_types.iter().zip(exported_input_types).enumerate() {
            let input_type = <&ArrayType>::try_from(input_type)?;
            if input_type.data_type() != exported_type.data_type()
                || input_type.static_shape().is_none()
                || input_type.static_shape() != exported_type.static_shape()
            {
                return Err(TypeError::invalid(format!(
                    "input {index} of `{EXPORTED_CALL_OPERATION_NAME}` has the type `{input_type}`, but the exported \
                     function takes `{exported_type}`",
                )));
            }
        }
        Ok(self.function.output_types().iter().cloned().map(Type::from).collect())
    }

    fn effects(&self) -> Cow<'_, Effects> {
        let boundary_mapping = self.function.boundary_mapping();
        let mut classes = EffectClasses::NONE;
        if boundary_mapping.has_ordered_io() {
            let class = if boundary_mapping.has_device_ordered_io() {
                EffectClass::DeviceOrderedIo
            } else {
                EffectClass::OrderedIo
            };
            classes = classes.union(EffectClasses::single(class));
        }
        if boundary_mapping.has_unordered_io() {
            classes = classes.union(EffectClasses::single(EffectClass::UnorderedIo));
        }
        if boundary_mapping.requires_assertion_handler() {
            classes = classes.union(EffectClasses::single(EffectClass::OrderedAssertion));
        }
        Cow::Owned(Effects::explicit(classes))
    }

    #[inline]
    fn rename_type_identities(
        &self,
        renaming: &TypeIdentityRenaming<<Type as CoreType>::Identity>,
    ) -> Result<Self, TypeError> {
        // The types of an exported function that can be called are static, so they have no identities to rename.
        let _ = renaming;
        Ok(self.clone())
    }

    fn render(&self, formatter: &mut std::fmt::Formatter<'_>, indentation: usize) -> std::fmt::Result {
        OperationFormatter::new(formatter, indentation, EXPORTED_CALL_OPERATION_NAME)?.bracketed(|operation| {
            operation.list("platforms", self.function.platforms())?;
            operation.field("digest", hex::encode(&self.digest[..8]))
        })
    }
}

impl_reference_dischargeable_operation!(@reference_free ExportedCallOperation);

impl<C: Domain<Type = Type>> InterpretableOperation<C> for ExportedCallOperation {
    fn interpret<D: InterpretationDriver<C>>(
        &self,
        context: &C,
        driver: &D,
        inputs: &[C::Value],
    ) -> Result<Vec<C::Value>, ProgramError> {
        let _ = (context, driver, inputs);
        Err(ProgramError::UnsupportedOperation {
            message: format!(
                "`{EXPORTED_CALL_OPERATION_NAME}` runs only through a session or a staging context, which lower its \
                 exported module",
            ),
        })
    }
}

// Partial evaluation uses the default fold-or-residualize policy. A call whose inputs are all known executes or stages
// through the parent context when it can, and a pure call remains residual when an eager parent cannot execute it.
impl<C: Context<Type = Type, Operation: From<ExportedCallOperation>>> PartiallyEvaluatableOperation<C>
    for ExportedCallOperation
{
}

impl<C: Context<Type = Type, Operation: From<ExportedCallOperation>>> BatchableOperation<C, ArrayIrBatchingPolicy>
    for ExportedCallOperation
{
    fn batch<D: BatchingDriver<C, ArrayIrBatchingPolicy>>(
        &self,
        context: &BatchingContext<C, ArrayIrBatchingPolicy>,
        driver: &D,
        inputs: &[ArrayIrBatch<C::Value>],
    ) -> Result<Vec<ArrayIrBatch<C::Value>>, BatchingError> {
        // An exported function is opaque and region free, so a call whose inputs are all replicated computes what each
        // batch item computes on its own, and it is bound unchanged, as JAX binds a primitive without a batching rule
        // when no input is mapped. A mapped input has no rule, as in JAX.
        let _ = driver;
        if let Some((index, mapped)) = inputs.iter().enumerate().find(|(_, input)| !input.batch_axis().is_replicated())
        {
            return Err(BatchingError::UnsupportedOperation {
                message: format!(
                    "`{EXPORTED_CALL_OPERATION_NAME}` has no batching rule for input {index} mapped at batch {}, \
                     because exported functions are opaque; export the batched function instead",
                    mapped.batch_axis(),
                ),
            });
        }
        let values = inputs.iter().map(|input| input.value().clone()).collect::<Vec<_>>();
        let outputs = context.parent().bind(self.clone(), Vec::new(), values.as_slice())?;
        Ok(outputs.into_iter().map(ArrayIrBatch::replicated).collect())
    }
}

impl_differentiable_operation! {
    ExportedCallOperation,
    jvp<C>
    where
        C: Context<Type = Type, Operation: From<ExportedCallOperation>>,
    {
        |operation, context, _driver, inputs| {
            // An exported function carries no forward mode rule, as in JAX, so only calls whose tangents are all zero
            // are differentiable in forward mode.
            if inputs.iter().any(|input| !input.tangent().is_zero()) {
                return Err(ProgramError::UnsupportedOperation {
                    message: format!(
                        "`{EXPORTED_CALL_OPERATION_NAME}` has no forward mode differentiation rule; export the \
                         function with a VJP order (refer to `ExportOptions::with_vjp_order`) to differentiate calls \
                         of it in reverse mode",
                    ),
                }
                .into());
            }

            // The primal call is replayed with zero output tangents, including when the call has no inputs and the
            // driver's usual zero tangent shortcut does not apply.
            let primals = inputs.iter().map(|input| input.primal().clone()).collect::<Vec<_>>();
            context
                .primal()
                .bind(operation.clone(), Vec::new(), primals.as_slice())?
                .into_iter()
                .map(DifferentiationDual::new_with_zero_tangent)
                .collect()
        }
    },
    transpose = @nonlinear,
}

impl LowerableOperation for ExportedCallOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[Type],
        output_types: &[Type],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = input_types;
        let function = self.function.as_ref();
        // TODO(eaplatanios): Support calls inside manual regions, which needs the module of the callee to be lowered
        // or rewritten for the local shards of the region instead of for the whole mesh.
        if context.manual_shard_map_boundary().is_some() {
            return Err(LoweringError::UnsupportedOperation {
                operation: EXPORTED_CALL_OPERATION_NAME.to_string(),
                reason: "an exported function cannot be called inside a manual region, because its module is \
                         partitioned over the whole mesh"
                    .to_string(),
            }
            .into());
        }

        // The platform index selects the body of the platform that the caller is lowered for, which the exported
        // function must have been exported for. Each target platform of a module is lowered as a whole, so the index
        // is a constant.
        let platform_index = match context.target_platform() {
            Some(platform) => {
                function.platforms().iter().position(|candidate| candidate == platform).ok_or_else(|| {
                    ExportError::UnsupportedPlatform {
                        platform: platform.to_string(),
                        platforms: function.platforms().to_vec(),
                    }
                })?
            }
            None if function.platforms().len() == 1 => 0,
            None => {
                return Err(LoweringError::UnsupportedOperation {
                    operation: EXPORTED_CALL_OPERATION_NAME.to_string(),
                    reason: "a lowering without a target platform cannot select among the platforms of the exported \
                             function"
                        .to_string(),
                }
                .into());
            }
        };

        // The shardings of the imported functions refer to the mesh of the module of the caller, which must therefore
        // have the topology of the logical mesh of the exported function.
        let shardy_partitioner = function.shardy_partitioner();
        if shardy_partitioner {
            context.require_mesh(function.mesh()).map_err(|error| match error {
                Error::Lowering(LoweringError::MeshTopologyMismatch { expected, .. }) => {
                    Error::from(ExportError::CallMeshMismatch { expected: function.mesh().clone(), actual: expected })
                }
                error => error,
            })?;
        }
        for requirement in function.runtime_requirements() {
            context.add_runtime_requirement(requirement.clone())?;
        }
        let symbol = ExportedModuleFunction::require(&self.function, self.digest, "main", context.program())?;

        // The entry function of the exported module takes its hidden inputs and the public inputs that it reads, in
        // logical order, then the ordered I/O token, and then the platform index.
        let (mut block, mlir_context, location) = (context.block(), context.mlir_context(), context.location());
        let boundary_mapping = function.boundary_mapping();
        let hidden_input_count = function.hidden_input_count();
        let mut arguments = Vec::with_capacity(boundary_mapping.input_array_count() + 2);
        for (index, slot) in boundary_mapping.input_mapping().iter().enumerate() {
            let Some(slot) = slot else {
                continue;
            };
            // TODO(eaplatanios): Pass the hidden inputs of the callee as hidden inputs of the caller, uploaded once
            // per load, instead of embedding them as constants of the module of the caller, which copies their data
            // into every caller and turns sharded data into full-size literals.
            let value = match index.checked_sub(hidden_input_count) {
                Some(public_index) => input_values[public_index],
                None => function.hidden_inputs()[index].lower_constant(&mut block, mlir_context, location)?,
            };
            let value = match shardy_partitioner {
                true => context.lower_sharding_constraint(
                    &function.expected_input_shardings()[*slot].with_unconstrained_dimensions_replicated(),
                    value,
                    OpenDimensions::None,
                    &mut block,
                    location,
                )?,
                false => value,
            };
            arguments.push(value);
        }
        if boundary_mapping.has_ordered_io() {
            arguments.push(context.effect_token(EffectClass::OrderedIo)?);
        }
        if boundary_mapping.platform_index_input_index().is_some() {
            let platform_index = i64::try_from(platform_index).unwrap();
            arguments.push(ArrayType::scalar(DataType::I32).lower_i64_splat(platform_index, &mut block, location)?);
        }

        // The entry function returns the arrays of the outputs that have slots, then the ordered I/O token.
        let mut result_types = boundary_mapping
            .executable_output_types(function.output_types())?
            .iter()
            .map(|r#type| Ok(r#type.lower(mlir_context, location)?.as_ref()))
            .collect::<Result<Vec<_>, Error>>()?;
        if boundary_mapping.has_ordered_io() {
            result_types.push(mlir_context.stable_hlo_token_type()?.as_ref());
        }
        let call = block.append_operation(func::call(
            symbol.as_ref(),
            func::CallProperties {
                arguments: arguments
                    .iter()
                    .map(|value| ValueAndAttributes { value: *value, attributes: None })
                    .collect(),
                results: result_types
                    .iter()
                    .map(|r#type| TypeAndAttributes { r#type: *r#type, attributes: None })
                    .collect(),
                no_inline: false,
            },
            location,
        )?)?;
        let results = (0..result_types.len()).map(|index| call.result(index).unwrap().as_ref()).collect::<Vec<_>>();
        if boundary_mapping.has_ordered_io() {
            context.set_effect_token(EffectClass::OrderedIo, *results.last().unwrap());
        }

        // Outputs without slots are statically shaped arrays of the zero data type, which need no data.
        let mut outputs = Vec::with_capacity(output_types.len());
        for (index, slot) in boundary_mapping.output_mapping().iter().enumerate() {
            let output = match slot {
                Some(slot) => results[*slot],
                None => function.output_types()[index].lower_i64_splat(0, &mut block, location)?,
            };
            let output = match shardy_partitioner && !function.open_outputs()[index] {
                true => context.lower_sharding_constraint(
                    &function.output_shardings()[index].with_unconstrained_dimensions_replicated(),
                    output,
                    OpenDimensions::None,
                    &mut block,
                    location,
                )?,
                false => output,
            };
            outputs.push(output);
        }
        Ok(outputs)
    }
}

/// Key of the private function that lowering imports for a function of the module of an exported function.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ExportedModuleFunctionKey {
    /// SHA-256 digest of the record of the exported function.
    digest: [u8; 32],

    /// Symbol of the function in the exported module.
    name: String,
}

/// Function of the module of an exported function, which lowering imports as a private function of the module of a
/// caller. Every function of the exported module is imported this way, and each import renames the references to the
/// other functions to the symbols that the module of the caller holds them under.
struct ExportedModuleFunction {
    /// Exported function whose module holds the function.
    function: Arc<ExportedFunction>,

    /// SHA-256 digest of the record of [`Self::function`].
    digest: [u8; 32],

    /// Symbol of the function in the exported module.
    name: String,
}

impl ExportedModuleFunction {
    /// Returns the symbol of the private function that the module of `lowering_context` holds for the function named
    /// `name` of the module of `function`, whose record has the SHA-256 digest `digest`, and registers that private
    /// function when the module holds none yet.
    fn require(
        function: &Arc<ExportedFunction>,
        digest: [u8; 32],
        name: &str,
        lowering_context: &ProgramLoweringContext,
    ) -> Result<Rc<str>, Error> {
        let key = ExportedModuleFunctionKey { digest, name: name.to_string() };
        let symbol = match name {
            "main" => EXPORTED_FUNCTION_SYMBOL.to_string(),
            name => format!("{EXPORTED_FUNCTION_SYMBOL}.{name}"),
        };
        let body = || {
            let program = Self { function: function.clone(), digest, name: name.to_string() };
            Ok(PrivateFunctionBody::Program(Rc::new(program)))
        };
        Ok(Rc::clone(lowering_context.require_function(key, &symbol, body)?.symbol()))
    }
}

impl PrivateFunctionProgram for ExportedModuleFunction {
    fn lower_private_function<'c, 't: 'c>(
        &self,
        symbol: &str,
        lowering_context: &ProgramLoweringContext,
        mlir_context: &'c MlirContext<'t>,
        location: LocationRef<'c, 't>,
    ) -> Result<func::DetachedFuncOperation<'c, 't>, Error> {
        let _ = location;
        let malformed = |reason: String| Error::from(ExportError::MalformedArtifact { reason });
        mlir_context.load_dialect(DialectHandle::func()?)?;
        mlir_context.load_dialect(DialectHandle::stable_hlo()?)?;
        mlir_context.load_dialect(DialectHandle::shardy()?)?;
        let module = self.function.deserialize_module(mlir_context)?;
        if self.name == "main" {
            self.function.validate_module(&module)?;
        }

        // The module holds functions and the mesh that their shardings refer to, which is not imported.
        let body = module.body()?;
        let mut names = Vec::new();
        for operation in body.operations()? {
            let operation = operation?;
            let operation_name = operation.name();
            let operation_name = operation_name
                .as_str()
                .map_err(|_| malformed("an operation name is not valid UTF-8".to_string()))?
                .to_string();
            match operation_name.as_str() {
                "func.func" => {
                    let name = operation.string_attribute("sym_name")?.string();
                    let name = name.as_str().map_err(|_| malformed("a symbol name is not valid UTF-8".to_string()))?;
                    names.push(name.to_string());
                }
                "sdy.mesh" => {}
                _ => {
                    return Err(malformed(format!(
                        "the module holds `{operation_name}` at its top level, which `{EXPORTED_CALL_OPERATION_NAME}` \
                         cannot import",
                    )));
                }
            }
        }
        let symbols = names
            .iter()
            .map(|name| Ok(Self::require(&self.function, self.digest, name, lowering_context)?.to_string()))
            .collect::<Result<Vec<_>, Error>>()?;

        // The functions are renamed in two steps, through symbols that neither the exported module nor the module of
        // the caller can hold, so that renaming one function never captures the references to another.
        let module_operation = module.as_operation()?;
        let temporary_symbols =
            (0..names.len()).map(|index| format!("ryft.exported.import.{index}")).collect::<Vec<_>>();
        for (old_symbols, new_symbols) in [(&names, &temporary_symbols), (&temporary_symbols, &symbols)] {
            for (old_symbol, new_symbol) in old_symbols.iter().zip(new_symbols) {
                if !module_operation.replace_symbol(old_symbol.as_str(), new_symbol.as_str()).is_success() {
                    return Err(malformed(format!("the references to `@{old_symbol}` cannot be renamed")));
                }
            }
            for operation in body.operations()? {
                let mut operation = operation?;
                if operation.name().as_str() != Ok("func.func") {
                    continue;
                }
                let name = operation.string_attribute("sym_name")?.string();
                let name = name.as_str().map_err(|_| malformed("a symbol name is not valid UTF-8".to_string()))?;
                if let Some(index) = old_symbols.iter().position(|old_symbol| old_symbol == name) {
                    operation.set_attribute("sym_name", mlir_context.string_attribute(new_symbols[index].as_str()));
                }
            }
        }

        // The function is detached from the exported module, which is dropped afterwards, and becomes private.
        let mut function = None;
        for operation in body.operations()? {
            let operation = operation?;
            if operation.name().as_str() == Ok("func.func")
                && operation.string_attribute("sym_name")?.string().as_str() == Ok(symbol)
            {
                function = Some(operation);
            }
        }
        let function = function.ok_or_else(|| malformed(format!("the module has no function `@{}`", self.name)))?;

        // SAFETY: The results of a `func.func` are not referenced, so removing it leaves no dangling reference, and its
        // handle is transferred to the returned operation, whose drop destroys it, so the detached operation that
        // `remove_operation` returns is forgotten rather than dropped.
        let function = unsafe {
            let (_, detached) = body.remove_operation(function)?;
            let detached = detached.unwrap();
            let handle = detached.to_c_api();
            std::mem::forget(detached);
            func::DetachedFuncOperation::from_c_api(handle, mlir_context)?
        };
        let mut function = function;
        function.set_attribute("sym_visibility", mlir_context.symbol_visibility_attribute(SymbolVisibility::Private));
        Ok(function)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use indoc::indoc;
    use pretty_assertions::assert_eq;
    use ryft_core::{
        BatchAxis, BatchAxisSpecification, Cos, DeviceMesh, Differentiate, DifferentiationTracer, Dimension,
        DimensionBounds, DimensionVariable, LogicalMesh, Max, MeshAxis, MeshAxisType, Print, Reduce, ReductionKind,
        Shape, ShardMapOptions, Sharding, ShardingDimension, Sin, Typed, ValueProjection, batch, shard_map,
    };

    use crate::sessions::tests::{domain_mesh, f32_vector, read_first_shard};
    use crate::tests::{cpu_client, execution_client, values_to_bytes};
    use crate::{
        Array, ExportOptions, Options, Session, StagedFunction, Value, ensure_print_handler_registered,
        with_captured_prints,
    };

    use super::*;

    /// Returns a session of a CPU client with `device_count` devices, the mesh `x` of all of them, and the function
    /// that computes the elementwise sine of an `f32` vector with four elements on that mesh, exported for the platform
    /// of the session.
    fn exported_sine(device_count: usize) -> (Session, DeviceMesh, ExportedFunction) {
        let client = cpu_client(device_count);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", device_count);
        let staged = crate::stage::<_, ArrayType, ArrayType>(
            |input| input.sin().unwrap(),
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)])),
            Options::new(mesh.clone()),
        )
        .unwrap();
        let exported = session.export_staged_function(&staged, &ExportOptions::new()).unwrap();
        (session, mesh, ExportedFunction::deserialize(&exported.serialize().unwrap()).unwrap())
    }

    #[test]
    fn test_exported_call_operation() {
        let (session, mesh, exported) = exported_sine(1);
        let operation = ExportedCallOperation::new(Arc::new(exported.clone())).unwrap();
        let digest = exported.record_digest().unwrap();
        assert_eq!(operation.name(), EXPORTED_CALL_OPERATION_NAME);
        assert_eq!(operation.function().platforms(), ["cpu".to_string()]);
        assert_eq!(
            operation.to_string(),
            format!("exported_call [platforms=[cpu], digest={}]", hex::encode(&digest[..8]))
        );
        assert_eq!(operation.effects().into_owned(), Effects::explicit(EffectClasses::NONE));

        // Calls are equal and hash equally when their exported functions have equal records.
        let same = ExportedCallOperation::new(Arc::new(exported)).unwrap();
        let other_staged = crate::stage::<_, ArrayType, ArrayType>(
            |input| input.clone() + input,
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)])),
            Options::new(mesh.clone()),
        )
        .unwrap();
        let other = session.export_staged_function(&other_staged, &ExportOptions::new()).unwrap();
        let other = ExportedCallOperation::new(Arc::new(other)).unwrap();
        assert_eq!(operation, same);
        assert_ne!(operation, other);
        assert_eq!(HashSet::from([operation.clone(), same, other]).len(), 2);

        // Exported functions with bounded dynamic shapes cannot be called.
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(8)).unwrap());
        let dynamic_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent)]));
        let dynamic =
            crate::stage::<_, ArrayType, ArrayType>(|input| input.clone() + input, dynamic_type, Options::new(mesh))
                .unwrap();
        let dynamic = session.export_staged_function(&dynamic, &ExportOptions::new()).unwrap();
        assert_eq!(
            ExportedCallOperation::new(Arc::new(dynamic)).map(|_| ()),
            Err(Error::Export(ExportError::UnsupportedDynamicCall)),
        );
    }

    #[test]
    fn test_exported_call_operation_type_inference() {
        let (_, _, exported) = exported_sine(1);
        let operation = ExportedCallOperation::new(Arc::new(exported)).unwrap();
        let vector_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)]));
        assert_eq!(
            operation.infer_output_types(&[Type::from(vector_type.clone())], &[]),
            Ok(vec![Type::from(vector_type.clone())]),
        );
        assert_eq!(
            operation.infer_output_types(&[], &[]),
            Err(TypeError::invalid(format!("`{EXPORTED_CALL_OPERATION_NAME}` takes 1 input(s), but it received 0"))),
        );
        let other_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(4)]));
        assert_eq!(
            operation.infer_output_types(&[Type::from(other_type.clone())], &[]),
            Err(TypeError::invalid(format!(
                "input 0 of `{EXPORTED_CALL_OPERATION_NAME}` has the type `{other_type}`, but the exported function \
                 takes `{vector_type}`",
            ))),
        );
    }

    #[test]
    fn test_exported_call_operation_lowering() {
        // The call passes its input to the imported entry function, constrained to the exported input sharding, and
        // constrains the result to the exported output sharding.
        let (session, mesh, exported) = exported_sine(1);
        let staged = crate::stage::<_, ArrayType, ArrayType>(
            |input| exported.call(vec![input.clone()]).unwrap().remove(0) + input,
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)])),
            Options::new(mesh),
        )
        .unwrap();
        let lowered = session.lower_staged_program(staged.staged_program(), None).unwrap();
        assert_eq!(
            lowered.stable_hlo(),
            indoc! {"
                module {
                  sdy.mesh @mesh = <[\"x\"=1]>
                  func.func private @exported(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> \
                        (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
                    %0 = stablehlo.sine %arg0 : tensor<4xf32>
                    %cst = stablehlo.constant dense<1.17549435E-38> : tensor<f32>
                    %1 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4xf32>
                    %2 = stablehlo.abs %arg0 : tensor<4xf32>
                    %3 = stablehlo.compare LT, %2, %1, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                    %4 = stablehlo.select %3, %arg0, %0 : tensor<4xi1>, tensor<4xf32>
                    return %4 : tensor<4xf32>
                  }
                  func.func @main(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> \
                        (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
                    %0 = sdy.sharding_constraint %arg0 <@mesh, [{}]> : tensor<4xf32>
                    %1 = call @exported(%0) : (tensor<4xf32>) -> tensor<4xf32>
                    %2 = sdy.sharding_constraint %1 <@mesh, [{}]> : tensor<4xf32>
                    %3 = stablehlo.add %2, %arg0 : tensor<4xf32>
                    return %3 : tensor<4xf32>
                  }
                }
            "},
        );
    }

    #[test]
    fn test_exported_function_call() {
        // A call inside a compiled function and an eager call compute what the compiled original function computes.
        let (session, mesh, exported) = exported_sine(1);
        let client = session.client();
        let vector_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)]));
        let caller = crate::stage::<_, ArrayType, ArrayType>(
            |input| exported.call(vec![input.clone()]).unwrap().remove(0) * input,
            vector_type.clone(),
            Options::new(mesh.clone()),
        )
        .unwrap();
        let original = crate::stage::<_, ArrayType, ArrayType>(
            |input| input.sin().unwrap() * input,
            vector_type,
            Options::new(mesh.clone()),
        )
        .unwrap();
        let caller = session.compile_staged_function(caller).unwrap();
        let original = session.compile_staged_function(original).unwrap();
        let input = f32_vector(&session, &mesh, &[0.0, 0.5, 1.0, 2.0]);
        let expected = original.executable().execute(&session, input.clone()).unwrap();
        let output = caller.executable().execute(&session, input.clone()).unwrap();
        assert_eq!(output.r#type(), expected.r#type());
        assert_eq!(read_first_shard::<f32>(client, &output), read_first_shard::<f32>(client, &expected));

        let sine = crate::stage::<_, ArrayType, ArrayType>(
            |input| input.sin().unwrap(),
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)])),
            Options::new(mesh),
        )
        .unwrap();
        let expected = session
            .compile_staged_function(sine)
            .unwrap()
            .executable()
            .execute(&session, input.clone())
            .unwrap();
        let outputs = exported.call(vec![input]).unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].r#type(), expected.r#type());
        assert_eq!(read_first_shard::<f32>(client, &outputs[0]), read_first_shard::<f32>(client, &expected));
    }

    #[test]
    fn test_exported_function_call_on_four_devices() {
        // A function whose input and output are split over four devices is called with its sharding, both inside a
        // compiled function on the same devices and eagerly.
        let client = cpu_client(4);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 4);
        let sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let vector_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(8)]));
        let options = Options::new(mesh.clone())
            .with_input_shardings(vec![sharding.clone()])
            .with_output_shardings(vec![sharding.clone()]);
        let square = crate::stage::<_, ArrayType, ArrayType>(
            |input| input.clone() * input,
            vector_type.clone(),
            options.clone(),
        )
        .unwrap();
        let exported = session.export_staged_function(&square, &ExportOptions::new()).unwrap();
        let exported = ExportedFunction::deserialize(&exported.serialize().unwrap()).unwrap();
        assert_eq!(exported.device_count(), 4);

        let caller = crate::stage::<_, ArrayType, ArrayType>(
            |input| exported.call(vec![input.clone()]).unwrap().remove(0) + input,
            vector_type.clone(),
            options.clone(),
        )
        .unwrap();
        let original = crate::stage::<_, ArrayType, ArrayType>(
            |input| input.clone() * input.clone() + input,
            vector_type.clone(),
            options,
        )
        .unwrap();
        let caller = session.compile_staged_function(caller).unwrap();
        let original = session.compile_staged_function(original).unwrap();
        let values = (0..8).map(|value| value as f32).collect::<Vec<_>>();
        let input = Array::from_host_buffer(
            &session,
            vector_type,
            mesh.clone(),
            Some(sharding.clone()),
            values_to_bytes(values.as_slice()).as_slice(),
        )
        .unwrap();
        let expected = original.executable().execute(&session, input.clone()).unwrap();
        let output = caller.executable().execute(&session, input.clone()).unwrap();
        assert_eq!(output.sharding(), expected.sharding());
        assert_eq!(
            output.copy_to_host().unwrap().elements::<f32>().unwrap(),
            expected.copy_to_host().unwrap().elements::<f32>().unwrap(),
        );

        let outputs = exported.call(vec![input]).unwrap();
        assert_eq!(outputs[0].sharding(), &sharding);
        assert_eq!(
            outputs[0].copy_to_host().unwrap().elements::<f32>().unwrap(),
            values.iter().map(|value| value * value).collect::<Vec<_>>(),
        );
    }

    #[test]
    fn test_exported_function_call_for_several_platforms() {
        // The caller passes the position of its own platform among the exported platforms as a constant, and the
        // functions of the exported module are imported under symbols of the module of the caller.
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 1);
        let vector_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)]));
        let maximum = crate::stage::<_, (ArrayType, ArrayType), ArrayType>(
            |(left, right)| left.max(&right).unwrap(),
            (vector_type.clone(), vector_type.clone()),
            Options::new(mesh.clone()),
        )
        .unwrap();
        let exported = session
            .export_staged_function(&maximum, &ExportOptions::new().with_platforms(["cuda", "cpu"]))
            .unwrap();
        let caller = crate::stage::<_, (ArrayType, ArrayType), ArrayType>(
            |(left, right)| exported.call(vec![left, right]).unwrap().remove(0),
            (vector_type.clone(), vector_type),
            Options::new(mesh.clone()),
        )
        .unwrap();
        let lowered = session.lower_staged_program(caller.staged_program(), None).unwrap();
        assert_eq!(
            lowered.stable_hlo(),
            indoc! {"
                module {
                  sdy.mesh @mesh = <[\"x\"=1]>
                  func.func private @exported(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}, \
                        %arg1: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}, %arg2: tensor<i32>) -> \
                        (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
                    %0 = \"stablehlo.case\"(%arg2) ({
                      %1 = func.call @exported.main.cuda(%arg0, %arg1) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                      stablehlo.return %1 : tensor<4xf32>
                    }, {
                      %1 = func.call @exported.main.cpu(%arg0, %arg1) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                      stablehlo.return %1 : tensor<4xf32>
                    }) : (tensor<i32>) -> tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                  func.func private @exported.main.cuda(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.maximum %arg0, %arg1 : tensor<4xf32>
                    %1 = stablehlo.compare NE, %arg0, %arg0, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                    %2 = stablehlo.compare NE, %arg1, %arg1, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                    %3 = stablehlo.select %2, %arg1, %0 : tensor<4xi1>, tensor<4xf32>
                    %4 = stablehlo.select %1, %arg0, %3 : tensor<4xi1>, tensor<4xf32>
                    return %4 : tensor<4xf32>
                  }
                  func.func private @exported.main.cpu(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.compare GT, %arg0, %arg1, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                    %1 = stablehlo.select %0, %arg0, %arg1 : tensor<4xi1>, tensor<4xf32>
                    %2 = stablehlo.negate %arg0 : tensor<4xf32>
                    %3 = stablehlo.compare EQ, %arg0, %arg1, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                    %4 = stablehlo.compare EQ, %arg0, %2, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                    %5 = stablehlo.and %3, %4 : tensor<4xi1>
                    %6 = stablehlo.add %arg0, %arg1 : tensor<4xf32>
                    %7 = stablehlo.select %5, %6, %1 : tensor<4xi1>, tensor<4xf32>
                    %8 = stablehlo.compare NE, %arg0, %arg0, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                    %9 = stablehlo.compare NE, %arg1, %arg1, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                    %10 = stablehlo.select %9, %arg1, %7 : tensor<4xi1>, tensor<4xf32>
                    %11 = stablehlo.select %8, %arg0, %10 : tensor<4xi1>, tensor<4xf32>
                    return %11 : tensor<4xf32>
                  }
                  func.func @main(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}, \
                        %arg1: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> \
                        (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
                    %0 = sdy.sharding_constraint %arg0 <@mesh, [{}]> : tensor<4xf32>
                    %1 = sdy.sharding_constraint %arg1 <@mesh, [{}]> : tensor<4xf32>
                    %c = stablehlo.constant dense<1> : tensor<i32>
                    %2 = call @exported(%0, %1, %c) : (tensor<4xf32>, tensor<4xf32>, tensor<i32>) -> tensor<4xf32>
                    %3 = sdy.sharding_constraint %2 <@mesh, [{}]> : tensor<4xf32>
                    return %3 : tensor<4xf32>
                  }
                }
            "},
        );

        let caller = session.compile_staged_function(caller).unwrap();
        let left = f32_vector(&session, &mesh, &[1.0, 5.0, -3.0, 0.0]);
        let right = f32_vector(&session, &mesh, &[2.0, 4.0, -4.0, 0.5]);
        let output = caller.executable().execute(&session, (left, right)).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &output), vec![2.0, 5.0, -3.0, 0.5]);
    }

    #[test]
    fn test_exported_function_call_on_the_execution_platform() {
        // The function is exported for the CPU and for CUDA, and a caller compiled on the platform that the tests
        // execute on selects the body of that platform and agrees with the original function.
        let client = execution_client();
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 1);
        let vector_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)]));
        let maximum = crate::stage::<_, (ArrayType, ArrayType), ArrayType>(
            |(left, right)| left.max(&right).unwrap(),
            (vector_type.clone(), vector_type.clone()),
            Options::new(mesh.clone()),
        )
        .unwrap();
        let exported = session
            .export_staged_function(&maximum, &ExportOptions::new().with_platforms(["cpu", "cuda"]))
            .unwrap();
        let exported = ExportedFunction::deserialize(&exported.serialize().unwrap()).unwrap();
        let caller = crate::stage::<_, (ArrayType, ArrayType), ArrayType>(
            |(left, right)| exported.call(vec![left, right]).unwrap().remove(0),
            (vector_type.clone(), vector_type),
            Options::new(mesh.clone()),
        )
        .unwrap();
        let caller = session.compile_staged_function(caller).unwrap();
        let original = session.compile_staged_function(maximum).unwrap();
        let left = f32_vector(&session, &mesh, &[1.0, 5.0, -3.0, 0.0]);
        let right = f32_vector(&session, &mesh, &[2.0, 4.0, -4.0, 0.5]);
        let expected = original.executable().execute(&session, (left.clone(), right.clone())).unwrap();
        let output = caller.executable().execute(&session, (left.clone(), right.clone())).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &output), vec![2.0, 5.0, -3.0, 0.5]);
        assert_eq!(read_first_shard::<f32>(client, &output), read_first_shard::<f32>(client, &expected));
        let outputs = exported.call(vec![left, right]).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &outputs[0]), read_first_shard::<f32>(client, &expected));
    }

    #[test]
    fn test_exported_function_call_with_hidden_inputs() {
        // The captured array of the exported function enters the module of the caller as a constant.
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 1);
        let vector_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)]));
        let staged = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, captures, input| Ok(captures[0].clone() + input),
            vec![f32_vector(&session, &mesh, &[1.0, 2.0, 3.0, 4.0])],
            vector_type.clone(),
            Options::new(mesh.clone()),
        )
        .unwrap();
        let exported = session.export_staged_function(&staged, &ExportOptions::new()).unwrap();
        let exported = ExportedFunction::deserialize(&exported.serialize().unwrap()).unwrap();
        assert_eq!(exported.hidden_input_count(), 1);
        let caller = crate::stage::<_, ArrayType, ArrayType>(
            |input| exported.call(vec![input]).unwrap().remove(0),
            vector_type,
            Options::new(mesh.clone()),
        )
        .unwrap();
        let caller = session.compile_staged_function(caller).unwrap();
        let input = f32_vector(&session, &mesh, &[0.5, 0.5, -1.0, 2.0]);
        let output = caller.executable().execute(&session, input.clone()).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &output), vec![1.5, 2.5, 2.0, 6.0]);
        let outputs = exported.call(vec![input]).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &outputs[0]), vec![1.5, 2.5, 2.0, 6.0]);
    }

    #[test]
    fn test_exported_function_call_with_ordered_effects() {
        // The prints of the exported function fire between the prints of the caller before and after the call, because
        // the call threads the ordered I/O token of the caller through the exported function.
        let client = cpu_client(1);
        ensure_print_handler_registered(client).unwrap();
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 1);
        let input_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(2)]));
        let staged = crate::stage::<_, ArrayType, ArrayType>(
            |input| {
                let input = input.print("exported input").unwrap();
                (input.clone() + input).print("exported output").unwrap()
            },
            input_type.clone(),
            Options::new(mesh.clone()),
        )
        .unwrap();
        let exported = session.export_staged_function(&staged, &ExportOptions::new()).unwrap();
        let exported = ExportedFunction::deserialize(&exported.serialize().unwrap()).unwrap();
        let operation = ExportedCallOperation::new(Arc::new(exported.clone())).unwrap();
        assert_eq!(operation.effects().into_owned(), Effects::explicit(EffectClasses::single(EffectClass::OrderedIo)));
        let caller = crate::stage::<_, ArrayType, ArrayType>(
            |input| {
                let input = input.print("before").unwrap();
                let output = exported.call(vec![input]).unwrap().remove(0);
                output.print("after").unwrap()
            },
            input_type.clone(),
            Options::new(mesh.clone()),
        )
        .unwrap();
        let caller = session.compile_staged_function(caller).unwrap();
        let input = Array::from_host_buffer(
            &session,
            input_type,
            mesh.clone(),
            None,
            values_to_bytes::<f64>(&[1.5, 2.5]).as_slice(),
        )
        .unwrap();
        let (output, lines) = with_captured_prints(|| caller.executable().execute(&session, input).unwrap());
        assert_eq!(
            lines,
            vec![
                "before: [1.5, 2.5]".to_string(),
                "exported input: [1.5, 2.5]".to_string(),
                "exported output: [3.0, 5.0]".to_string(),
                "after: [3.0, 5.0]".to_string(),
            ],
        );
        assert_eq!(output.copy_to_host().unwrap().elements::<f64>().unwrap(), vec![3.0, 5.0]);
    }

    #[test]
    fn test_exported_function_call_rejects_unsupported_calls() {
        let (session, mesh, exported) = exported_sine(1);
        let matrix_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(3), Dimension::Static(4)]))
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 2))
            .unwrap();
        let matrix = Array::from_host_buffer(
            &session,
            matrix_type,
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&[0.0; 12]).as_slice(),
        )
        .unwrap();

        // A mapped input has no batching rule.
        let error = batch(
            |x| Ok(exported.call(vec![ValueProjection::<ArrayType>::into_projected(x)?])?.remove(0).into_value()),
            Value::Array(matrix),
            BatchAxis::new(0),
            BatchAxis::new(0),
            BatchAxisSpecification::default(),
        )
        .unwrap_err();
        assert_eq!(
            error.to_string(),
            format!(
                "`{EXPORTED_CALL_OPERATION_NAME}` has no batching rule for input 0 mapped at batch axis 0, because \
                 exported functions are opaque; export the batched function instead",
            ),
        );

        // A live tangent has no forward mode rule.
        let input = Value::Array(f32_vector(&session, &mesh, &[0.0, 0.5, 1.0, 2.0]));
        let error = session
            .differentiate_at(input.clone())
            .jvp(input, |x: DifferentiationTracer<Session>| {
                Ok(exported.call(vec![ValueProjection::<ArrayType>::into_projected(x)?])?.remove(0).into_value())
            })
            .unwrap_err();
        assert_eq!(
            error.to_string(),
            format!(
                "`{EXPORTED_CALL_OPERATION_NAME}` has no forward mode differentiation rule; export the function with \
                 a VJP order (refer to `ExportOptions::with_vjp_order`) to differentiate calls of it in reverse mode",
            ),
        );

        // The mesh of the caller must have the topology of the exported mesh.
        let client = cpu_client(4);
        let session = Session::builder().client(client).build().unwrap();
        let four_devices = domain_mesh(client, "x", 4);
        let vector_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)]));
        let caller = crate::stage::<_, ArrayType, ArrayType>(
            |input| exported.call(vec![input]).unwrap().remove(0),
            vector_type,
            Options::new(four_devices.clone()),
        )
        .unwrap();
        assert_eq!(
            session.compile_staged_function(caller).map(|_| ()),
            Err(Error::Export(ExportError::CallMeshMismatch {
                expected: mesh.logical_mesh().clone(),
                actual: four_devices.logical_mesh().clone(),
            })),
        );

        // A call cannot appear inside a manual region.
        let manual_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 4, MeshAxisType::Manual).unwrap()]).unwrap();
        let manual_sharding = Sharding::new(manual_mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let local_function = crate::stage::<_, ArrayType, ArrayType>(
            |input| input.sin().unwrap(),
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)])),
            Options::new(four_devices.clone()),
        )
        .unwrap();
        let local = session.export_staged_function(&local_function, &ExportOptions::new()).unwrap();
        let caller = crate::stage::<_, ArrayType, ArrayType>(
            |input| {
                shard_map(
                    |local_input| Ok(local.call(vec![local_input])?.remove(0)),
                    input,
                    manual_mesh.clone(),
                    manual_sharding.clone(),
                    manual_sharding.clone(),
                    ShardMapOptions::new(),
                )
                .unwrap()
            },
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(16)])),
            Options::new(four_devices),
        )
        .unwrap();
        assert_eq!(
            session.compile_staged_function(caller).map(|_| ()),
            Err(Error::Lowering(LoweringError::UnsupportedOperation {
                operation: EXPORTED_CALL_OPERATION_NAME.to_string(),
                reason: "an exported function cannot be called inside a manual region, because its module is \
                         partitioned over the whole mesh"
                    .to_string(),
            })),
        );
    }

    #[test]
    fn test_exported_function_call_differentiation() {
        // The gradient of a call of a function exported with a VJP order of 1 is computed by the exported VJP, and it
        // equals the gradient of the original function, in a compiled caller and eagerly.
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 1);
        let vector_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)]));
        let original = crate::stage::<_, ArrayType, ArrayType>(
            |input| (input.sin().unwrap() * input).reduce(&[0], ReductionKind::Sum).unwrap(),
            vector_type.clone(),
            Options::new(mesh.clone()),
        )
        .unwrap();
        let exported = session.export_staged_function(&original, &ExportOptions::new().with_vjp_order(1)).unwrap();
        let exported = ExportedFunction::deserialize(&exported.serialize().unwrap()).unwrap();
        let caller = crate::stage::<_, ArrayType, ArrayType>(
            |input| exported.call(vec![input]).unwrap().remove(0),
            vector_type,
            Options::new(mesh.clone()),
        )
        .unwrap();
        let input = f32_vector(&session, &mesh, &[0.0, 0.5, 1.0, 2.0]);
        let expected = session
            .compile_staged_function(original)
            .unwrap()
            .gradient(&session)
            .unwrap()
            .executable()
            .execute(&session, input.clone())
            .unwrap();
        let caller = session.compile_staged_function(caller).unwrap();
        let gradient = caller.gradient(&session).unwrap().executable().execute(&session, input.clone()).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &gradient), read_first_shard::<f32>(client, &expected));
        let (_, gradient) = session
            .differentiate_at(Value::Array(input.clone()))
            .value_and_gradient(|x| {
                Ok(exported.call(vec![ValueProjection::<ArrayType>::into_projected(x)?])?.remove(0).into_value())
            })
            .unwrap();
        let Value::Array(gradient) = gradient else {
            panic!("unexpected gradient `{gradient:?}`");
        };
        assert_eq!(read_first_shard::<f32>(client, &gradient), read_first_shard::<f32>(client, &expected));

        // Forward mode differentiation remains rejected.
        let input = Value::Array(input);
        let error = session
            .differentiate_at(input.clone())
            .jvp(input, |x: DifferentiationTracer<Session>| {
                Ok(exported.call(vec![ValueProjection::<ArrayType>::into_projected(x)?])?.remove(0).into_value())
            })
            .unwrap_err();
        assert_eq!(
            error.to_string(),
            format!(
                "cannot apply forward mode differentiation to a `composite` call of `{EXPORTED_CALL_OPERATION_NAME}` \
                 that has only reverse mode rules; it supports only reverse mode differentiation (e.g., `vjp`, \
                 `value_and_gradient`, or `jacobian_reverse`)",
            ),
        );
    }

    #[test]
    fn test_exported_function_call_differentiation_of_second_order() {
        // The second derivative of `x³` is `6x`. A call of a function exported with a VJP order of 2 has it, while a
        // call of a function exported with a VJP order of 1 reaches the forward mode rule of the exported VJP.
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 1);
        let scalar_type = ArrayType::scalar(DataType::F32);
        let cube = crate::stage::<_, ArrayType, ArrayType>(
            |input| input.clone() * input.clone() * input,
            scalar_type.clone(),
            Options::new(mesh.clone()),
        )
        .unwrap();
        let input =
            Array::from_host_buffer(&session, scalar_type.clone(), mesh.clone(), None, 2f32.to_ne_bytes().as_slice())
                .unwrap();
        let second_derivative = |vjp_order: usize| {
            let exported =
                session.export_staged_function(&cube, &ExportOptions::new().with_vjp_order(vjp_order)).unwrap();
            let exported = ExportedFunction::deserialize(&exported.serialize().unwrap()).unwrap();
            let caller = crate::stage::<_, ArrayType, ArrayType>(
                |input| exported.call(vec![input]).unwrap().remove(0),
                scalar_type.clone(),
                Options::new(mesh.clone()),
            )
            .unwrap();
            session
                .compile_staged_function(caller)?
                .gradient(&session)?
                .gradient(&session)?
                .executable()
                .execute(&session, input.clone())
        };
        let output = second_derivative(2).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &output), vec![12.0]);
        assert_eq!(
            second_derivative(1).map(|_| ()).unwrap_err().to_string(),
            format!(
                "`{EXPORTED_CALL_OPERATION_NAME}` has no forward mode differentiation rule; export the function with \
                 a VJP order (refer to `ExportOptions::with_vjp_order`) to differentiate calls of it in reverse mode",
            ),
        );
    }

    #[test]
    fn test_exported_function_call_differentiation_with_zero_cotangents() {
        // The second input does not affect the output, so its cotangent is zero, and the exported module does not even
        // read it.
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 1);
        let vector_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)]));
        let original = crate::stage::<_, (ArrayType, ArrayType), ArrayType>(
            |(left, _)| left.sin().unwrap().reduce(&[0], ReductionKind::Sum).unwrap(),
            (vector_type.clone(), vector_type.clone()),
            Options::new(mesh.clone()),
        )
        .unwrap();
        let exported = session.export_staged_function(&original, &ExportOptions::new().with_vjp_order(1)).unwrap();
        assert_eq!(exported.input_shardings()[1], None);
        let left = f32_vector(&session, &mesh, &[0.0, 0.5, 1.0, 2.0]);
        let right = f32_vector(&session, &mesh, &[1.0, 1.0, 1.0, 1.0]);
        let (_, (left_gradient, right_gradient)) = session
            .differentiate_at((Value::Array(left.clone()), Value::Array(right)))
            .value_and_gradient(|(left, right)| {
                let inputs = vec![
                    ValueProjection::<ArrayType>::into_projected(left)?,
                    ValueProjection::<ArrayType>::into_projected(right)?,
                ];
                Ok(exported.call(inputs)?.remove(0).into_value())
            })
            .unwrap();
        let (Value::Array(left_gradient), Value::Array(right_gradient)) = (left_gradient, right_gradient) else {
            panic!("unexpected gradients");
        };
        let cosine = crate::stage::<_, ArrayType, ArrayType>(
            |input| input.cos().unwrap(),
            vector_type,
            Options::new(mesh.clone()),
        )
        .unwrap();
        let expected = session.compile_staged_function(cosine).unwrap().executable().execute(&session, left).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &left_gradient), read_first_shard::<f32>(client, &expected));
        assert_eq!(read_first_shard::<f32>(client, &right_gradient), vec![0.0; 4]);
    }
}
