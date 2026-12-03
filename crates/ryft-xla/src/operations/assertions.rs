use std::num::NonZeroUsize;
use std::sync::Arc;

use ryft_core::macros::check_count;
use ryft_core::{
    ArrayType, AssertOperation, AssertionError, AssertionFailure, CONCATENATE_OPERATION_NAME, ComparisonDirection,
    DIMENSION_ADD_OPERATION_NAME, DIMENSION_DIV_OPERATION_NAME, DIMENSION_FROM_SCALAR_OPERATION_NAME,
    DIMENSION_MUL_OPERATION_NAME, DIMENSION_POW_OPERATION_NAME, DIMENSION_REM_OPERATION_NAME,
    DIMENSION_SUB_OPERATION_NAME, DYNAMIC_SLICE_OPERATION_NAME, DataType, Dimension, DimensionType, DimensionVariable,
    EffectClass, GUARD_OPERATION_NAME, GuardOperation, PAD_OPERATION_NAME, RESHAPE_OPERATION_NAME,
};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::dialects::stable_hlo::{CustomCallApiVersion, CustomCallMemoryLayouts};
use ryft_mlir::{
    Attribute, Block, BlockRef, Context as MlirContext, DictionaryAttributeRef, LocationRef,
    Operation as MlirOperation, TensorTypeRef, Type as MlirType, Value as MlirValue, ValueRef,
};
use ryft_pjrt::extensions::ffi::{
    FfiAttribute, FfiBuffer, FfiBufferType, FfiCallFrame, FfiError, FfiExecutionStage, FfiHandler, FfiHandlerTraits,
    FfiInput, FfiScalar, FfiStream, FfiTypeId, XLA_FFI_CallFrame, XLA_FFI_Error, XLA_FFI_Handler,
};
use ryft_pjrt::{Client, Error as PjrtError};

use crate::devices::DeviceDriver;
use crate::lowering::effects::EffectTokens;
use crate::operations::comparisons::ComparisonDirectionLoweringExtension;
use crate::sessions::effects::EffectCallbackGuard;
use crate::{
    ArrayTypeLoweringExtension, Error, ExecutionError, LowerableOperation, LoweringContext, LoweringError,
    PhysicalStoragePadding, ProgramLoweringOperation, RuntimeExtension, RuntimeProvider, RuntimeRequirement, Type,
    TypeLoweringExtension, ValueRefExtension, dimension_extent_to_i64, lower_index_constant,
};

impl LowerableOperation for AssertOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = output_types;
        context.add_runtime_requirement(RuntimeRequirement::builtin(ASSERT_CUSTOM_CALL_TARGET))?;
        let (mut block, mlir_context, location) = (context.block(), context.mlir_context(), context.location());
        lower_assert(
            self.message(),
            self.labels(),
            self.failure_limit(),
            input_types,
            input_values,
            context.effect_tokens_mut(),
            &mut block,
            mlir_context,
            location,
        )?;
        Ok(Vec::new())
    }
}

impl LowerableOperation for AssertOperation<Type> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[Type],
        output_types: &[Type],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = output_types;
        context.add_runtime_requirement(RuntimeRequirement::builtin(ASSERT_CUSTOM_CALL_TARGET))?;

        // First-class dimensions cross the custom call boundary as `i64` scalars. Type inference rejects references.
        let input_types = input_types
            .iter()
            .map(|input_type| match input_type {
                Type::Dimension(_) => Ok(ArrayType::scalar(DataType::I64)),
                input_type => <&ArrayType>::try_from(input_type).cloned(),
            })
            .collect::<Result<Vec<_>, _>>()?;

        let (mut block, mlir_context, location) = (context.block(), context.mlir_context(), context.location());
        lower_assert(
            self.message(),
            self.labels(),
            self.failure_limit(),
            &input_types,
            input_values,
            context.effect_tokens_mut(),
            &mut block,
            mlir_context,
            location,
        )?;
        Ok(Vec::new())
    }
}

impl LowerableOperation for GuardOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let declared_types = self.declared_types().iter().cloned().map(Type::from).collect::<Vec<_>>();
        let input_types = input_types.iter().cloned().map(Type::from).collect::<Vec<_>>();
        let output_types = output_types.iter().cloned().map(Type::from).collect::<Vec<_>>();
        lower_guard_with_outputs(context, self.boundary(), &declared_types, input_values, &input_types, &output_types)
    }
}

impl LowerableOperation for GuardOperation<Type> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[Type],
        output_types: &[Type],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        lower_guard_with_outputs(
            context,
            self.boundary(),
            self.declared_types(),
            input_values,
            input_types,
            output_types,
        )
    }
}

/// Name of the typed XLA FFI custom call that reports failed runtime assertions.
pub(crate) const ASSERT_CUSTOM_CALL_TARGET: &str = "ryft.assert";

/// Runtime assertion that a [`ASSERT_CUSTOM_CALL_TARGET`] custom call carries in its backend configuration.
/// Each variant is one kind of check, and it determines what the call observes after its predicate, how the handler
/// evaluates those observations, and which diagnostic a failure reports. [`Self::lower`] writes an assertion as the
/// backend configuration of its custom call, and [`Self::from_call_frame`] reads it back in the handler. The predicate
/// is always the first input of the call. Checks that use checked or wide arithmetic compare an operand with zero
/// for the device predicate. Their host callback evaluates the check from the observed values.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Assertion<'a> {
    /// General assertion with a literal message. Its scalar predicate is followed by one scalar observation
    /// for each label.
    Generic {
        /// Literal diagnostic message.
        message: &'a str,

        /// Diagnostic names of the observations, in input order.
        labels: Vec<&'a str>,
    },

    /// Elementwise assertion that reports a bounded number of failing elements. Its predicate array is followed by one
    /// observation for each label and then by one logical extent for each predicate axis.
    Elements {
        /// Literal diagnostic message.
        message: &'a str,

        /// Diagnostic names of the observations, in input order.
        labels: Vec<&'a str>,

        /// Maximum number of failing elements to report.
        failure_limit: NonZeroUsize,

        /// Rank of the predicate, which is also the number of its logical extents.
        predicate_rank: usize,
    },

    /// Check that the scalar from which `dimension_from_scalar` makes a dimension is within the bounds of that
    /// dimension. It observes the scalar.
    Bounds {
        /// Diagnostic name of the dimension.
        dimension: &'a str,

        /// Rendered declared bounds of the dimension.
        bounds: &'a str,
    },

    /// Check that a `reshape` preserves the number of elements. It observes the input extents followed
    /// by the output extents.
    Reshape {
        /// Number of observed extents that belong to the input.
        input_rank: usize,
    },

    /// Check of the explicit output extent of one `pad` axis. It observes the input extent and the output extent.
    Pad {
        /// Padded axis.
        axis: usize,

        /// Low edge padding of the axis, which is negative when it crops.
        low: i64,

        /// High edge padding of the axis, which is negative when it crops.
        high: i64,

        /// Interior padding of the axis.
        interior: usize,
    },

    /// Check that the explicit output extent of a `concatenate` is the sum of the input extents of its axis.
    /// It observes the output extent followed by every input extent.
    Concatenate {
        /// Concatenation axis.
        axis: usize,
    },

    /// Bounds check of one `dynamic_slice` axis. It observes the input extent, the start, and the size.
    DynamicSlice {
        /// Sliced axis.
        axis: usize,

        /// Stride of the axis.
        stride: usize,
    },

    /// Check of one checked dimension arithmetic operation. It observes the left and the right operand.
    Arithmetic {
        /// Checked operation.
        operation: DimensionArithmetic,

        /// Diagnostic name of the left operand.
        left: &'a str,

        /// Diagnostic name of the right operand.
        right: &'a str,
    },
}

impl<'a> Assertion<'a> {
    /// Reads the assertion that the custom call of `call_frame` carries, as [`Self::configuration`] writes it.
    /// Attributes that the assertion does not use are ignored.
    fn from_call_frame(call_frame: &FfiCallFrame<'a>) -> Result<Self, FfiError> {
        // The attributes are decoded once. Looking each field up in the call frame would decode all of them again.
        let attributes = call_frame.attributes().collect::<Result<Vec<_>, _>>()?;

        let attribute = |name: &str| -> Result<FfiAttribute<'a>, FfiError> {
            attributes
                .iter()
                .find(|(attribute_name, _)| *attribute_name == name)
                .map(|(_, attribute)| *attribute)
                .ok_or_else(|| {
                    FfiError::invalid_argument(format!(
                        "missing required `{name}` attribute in the `{ASSERT_CUSTOM_CALL_TARGET}` custom call",
                    ))
                })
        };

        let string = |name: &str| -> Result<&'a str, FfiError> {
            match attribute(name)? {
                FfiAttribute::String { string } => Ok(string),
                _ => Err(FfiError::invalid_argument(format!(
                    "expected the `{name}` attribute of `{ASSERT_CUSTOM_CALL_TARGET}` to be a string",
                ))),
            }
        };

        let integer = |name: &str| -> Result<i64, FfiError> {
            match attribute(name)? {
                FfiAttribute::Scalar { scalar: FfiScalar::I64(value) } => Ok(value),
                _ => Err(FfiError::invalid_argument(format!(
                    "expected the `{name}` attribute of `{ASSERT_CUSTOM_CALL_TARGET}` to be a 64-bit signed integer",
                ))),
            }
        };

        let index = |name: &str| -> Result<usize, FfiError> {
            usize::try_from(integer(name)?).map_err(|_| {
                FfiError::invalid_argument(format!(
                    "expected the `{name}` attribute of `{ASSERT_CUSTOM_CALL_TARGET}` to be non-negative",
                ))
            })
        };

        let labels = || -> Result<Vec<&'a str>, FfiError> {
            (0..index("label_count")?)
                .map(|label_index| string(format!("label_{label_index}").as_str()))
                .collect()
        };

        Ok(match string("kind")? {
            "generic" => Self::Generic { message: string("message")?, labels: labels()? },
            "elements" => Self::Elements {
                message: string("message")?,
                labels: labels()?,
                failure_limit: NonZeroUsize::new(index("failure_limit")?)
                    .ok_or_else(|| FfiError::invalid_argument("invalid assertion failure limit"))?,
                predicate_rank: index("predicate_rank")?,
            },
            DIMENSION_FROM_SCALAR_OPERATION_NAME => {
                Self::Bounds { dimension: string("dimension")?, bounds: string("bounds")? }
            }
            RESHAPE_OPERATION_NAME => Self::Reshape { input_rank: index("input_rank")? },
            PAD_OPERATION_NAME => Self::Pad {
                axis: index("axis")?,
                low: integer("low")?,
                high: integer("high")?,
                interior: index("interior")?,
            },
            CONCATENATE_OPERATION_NAME => Self::Concatenate { axis: index("axis")? },
            DYNAMIC_SLICE_OPERATION_NAME => Self::DynamicSlice { axis: index("axis")?, stride: index("stride")? },
            kind => match DimensionArithmetic::from_name(kind) {
                Some(operation) => Self::Arithmetic { operation, left: string("left")?, right: string("right")? },
                None => {
                    return Err(FfiError::invalid_argument(format!(
                        "unsupported `kind` value `{kind}` for `{ASSERT_CUSTOM_CALL_TARGET}`",
                    )));
                }
            },
        })
    }

    /// Returns the dictionary for the StableHLO custom call's `backend_config` attribute. It holds the assertion's
    /// `kind` and one attribute for each field. Names are string attributes and numbers are 64-bit integer attributes.
    /// Labels use `label_count` and the attributes `label_0`, `label_1`, and so on, because the custom call's
    /// configuration has no array of strings.
    fn configuration<'c, 't>(
        &self,
        mlir_context: &'c MlirContext<'t>,
    ) -> Result<DictionaryAttributeRef<'c, 't>, Error> {
        let string = |name: &str, value: &str| {
            mlir_context.named_attribute(mlir_context.identifier(name), mlir_context.string_attribute(value))
        };

        let integer = |name: &str, value: i64| {
            mlir_context.named_attribute(
                mlir_context.identifier(name),
                mlir_context.integer_attribute(mlir_context.signless_integer_type(64), value),
            )
        };

        let index = |name: &str, value: usize| Ok::<_, Error>(integer(name, dimension_extent_to_i64(value)?));

        let kind = match self {
            Self::Generic { .. } => "generic",
            Self::Elements { .. } => "elements",
            Self::Bounds { .. } => DIMENSION_FROM_SCALAR_OPERATION_NAME,
            Self::Reshape { .. } => RESHAPE_OPERATION_NAME,
            Self::Pad { .. } => PAD_OPERATION_NAME,
            Self::Concatenate { .. } => CONCATENATE_OPERATION_NAME,
            Self::DynamicSlice { .. } => DYNAMIC_SLICE_OPERATION_NAME,
            Self::Arithmetic { operation, .. } => operation.name(),
        };

        let mut attributes = vec![string("kind", kind)];
        match self {
            Self::Generic { message, labels } | Self::Elements { message, labels, .. } => {
                attributes.push(string("message", message));
                attributes.push(index("label_count", labels.len())?);
                for (label_index, label) in labels.iter().enumerate() {
                    attributes.push(string(format!("label_{label_index}").as_str(), label));
                }
                if let Self::Elements { failure_limit, predicate_rank, .. } = self {
                    attributes.push(index("failure_limit", failure_limit.get())?);
                    attributes.push(index("predicate_rank", *predicate_rank)?);
                }
            }
            Self::Bounds { dimension, bounds } => {
                attributes.extend([string("dimension", dimension), string("bounds", bounds)]);
            }
            Self::Reshape { input_rank } => attributes.push(index("input_rank", *input_rank)?),
            Self::Pad { axis, low, high, interior } => attributes.extend([
                index("axis", *axis)?,
                integer("low", *low),
                integer("high", *high),
                index("interior", *interior)?,
            ]),
            Self::Concatenate { axis } => attributes.push(index("axis", *axis)?),
            Self::DynamicSlice { axis, stride } => {
                attributes.extend([index("axis", *axis)?, index("stride", *stride)?]);
            }
            Self::Arithmetic { left, right, .. } => attributes.extend([string("left", left), string("right", right)]),
        }

        Ok(mlir_context.dictionary_attribute(&attributes))
    }

    /// Lowers this assertion to one [`ASSERT_CUSTOM_CALL_TARGET`] custom call appended to `block`, whose inputs are the
    /// `predicate` followed by the `observed_values` of the kind of this assertion. The call advances only the ordered
    /// assertion chain of `effect_tokens`.
    pub(crate) fn lower<'b, 'c: 'b, 't: 'c>(
        &self,
        predicate: ValueRef<'b, 'c, 't>,
        observed_values: &[ValueRef<'b, 'c, 't>],
        effect_tokens: &mut EffectTokens<'b, 'c, 't>,
        block: &mut BlockRef<'b, 'c, 't>,
        location: LocationRef<'c, 't>,
    ) -> Result<(), Error> {
        let mlir_context = block.context();
        let input_token = effect_tokens.get_or_create(EffectClass::OrderedAssertion, block, location)?;
        let mut inputs = Vec::with_capacity(2 + observed_values.len());
        inputs.push(predicate);
        inputs.extend_from_slice(observed_values);
        inputs.push(input_token);
        let layouts = inputs
            .iter()
            .map(|input| {
                Ok(input
                    .r#type()?
                    .cast::<TensorTypeRef>()
                    .map(|tensor| (0..tensor.dimensions().count()).rev().collect::<Vec<_>>())
                    .unwrap_or_default())
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let layouts = layouts
            .iter()
            .any(|layout| !layout.is_empty())
            .then_some(CustomCallMemoryLayouts { operands: layouts, results: vec![Vec::new()] });
        let configuration = self.configuration(mlir_context)?;
        let operation = block.append_operation(stable_hlo::custom_call(
            inputs.as_slice(),
            ASSERT_CUSTOM_CALL_TARGET,
            true,
            Some(configuration.as_ref()),
            CustomCallApiVersion::TypedFfi,
            &[],
            layouts,
            &[],
            None,
            &[mlir_context.stable_hlo_token_type()?],
            location,
        )?)?;
        effect_tokens.set(EffectClass::OrderedAssertion, operation.result(0)?.as_ref());
        Ok(())
    }
}

/// Checked arithmetic operation on dimensions, whose runtime check an [`Assertion::Arithmetic`] carries.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum DimensionArithmetic {
    /// Addition, which fails when the sum overflows.
    Add,

    /// Subtraction, which fails when the right operand exceeds the left one.
    Sub,

    /// Multiplication, which fails when the product overflows.
    Mul,

    /// Flooring division, which fails when the divisor is zero.
    Div,

    /// Remainder, which fails when the divisor is zero.
    Rem,

    /// Exponentiation, which fails when the power overflows.
    Pow,
}

impl DimensionArithmetic {
    /// Returns the operation whose [name](Self::name) is `name`, if there is one.
    fn from_name(name: &str) -> Option<Self> {
        [Self::Add, Self::Sub, Self::Mul, Self::Div, Self::Rem, Self::Pow]
            .into_iter()
            .find(|operation| operation.name() == name)
    }

    /// Returns the `ryft-core` operation name used as the `kind` of this operation's assertion.
    fn name(self) -> &'static str {
        match self {
            Self::Add => DIMENSION_ADD_OPERATION_NAME,
            Self::Sub => DIMENSION_SUB_OPERATION_NAME,
            Self::Mul => DIMENSION_MUL_OPERATION_NAME,
            Self::Div => DIMENSION_DIV_OPERATION_NAME,
            Self::Rem => DIMENSION_REM_OPERATION_NAME,
            Self::Pow => DIMENSION_POW_OPERATION_NAME,
        }
    }

    /// Evaluates the check of this operation on the operands `left` and `right`, whose diagnostic names are
    /// `left_name` and `right_name`, and returns the same diagnostic as eager execution on failure.
    fn validate(self, left_name: &str, left: i64, right_name: &str, right: i64) -> Result<(), String> {
        let valid = match self {
            Self::Add => left.checked_add(right).is_some(),
            Self::Sub => left >= right,
            Self::Mul => left.checked_mul(right).is_some(),
            Self::Div | Self::Rem => right > 0,
            Self::Pow => {
                // Bases zero and one fit for every non-negative exponent. For larger bases, an exponent beyond
                // the `u32` range accepted by `checked_pow` already implies overflow in the `i64` FFI carrier.
                left >= 0
                    && right >= 0
                    && (left <= 1 || u32::try_from(right).is_ok_and(|exponent| left.checked_pow(exponent).is_some()))
            }
        };

        if valid {
            return Ok(());
        }

        // Static types label operands by their literal extents. Report operand roles instead, retaining meaningful
        // symbolic names as additional context without making the observed values look like numeric self-assignments.
        let observation = |role: &str, name: &str, value: i64| {
            if name == role || name.parse::<i64>().is_ok() {
                format!("{role}={value}")
            } else {
                format!("{role} (`{name}`)={value}")
            }
        };

        let name = self.name();
        let observations =
            format!("{}, {}", observation("left", left_name, left), observation("right", right_name, right));
        Err(match self {
            Self::Add | Self::Mul | Self::Pow => {
                format!("dimension arithmetic overflow in `{name}`; got {observations}")
            }
            Self::Sub => format!("`{name}` requires left >= right; got {observations}"),
            Self::Div | Self::Rem => format!("`{name}` requires right > 0; got {observations}"),
        })
    }
}

/// Registers the [`ASSERT_CUSTOM_CALL_TARGET`] handler with the plugin backing `client`. Registration is lazy and
/// repeated for each session. XLA accepts re-registration of an identical handler, so no process-global bookkeeping is
/// needed. The CPU handler reads its operands from host memory. The CUDA and ROCm handlers copy them to the host
/// through the invocation's CUDA or HIP stream before applying the same validation and diagnostic logic.
pub fn ensure_assertion_handler_is_registered(client: &Client<'_>) -> Result<(), Error> {
    let platform_name = client.platform_name()?.into_owned();

    let handler: XLA_FFI_Handler = if platform_name.eq_ignore_ascii_case("cpu") {
        handle_assertion_for_host
    } else if platform_name.eq_ignore_ascii_case("cuda") {
        handle_assertion_for_cuda
    } else if platform_name.eq_ignore_ascii_case("rocm") {
        handle_assertion_for_rocm
    } else {
        // XLA supplies device pointers on GPU platforms, so each supported GPU handler needs a driver that can
        // copy its operands to the host on the invocation's stream.
        return Err(PjrtError::unimplemented(format!(
            "compiled runtime assertions are not supported on XLA platform `{platform_name}`",
        ))
        .into());
    };

    client.register_ffi_handler(
        ASSERT_CUSTOM_CALL_TARGET,
        platform_name,
        FfiHandler::from(handler),
        FfiHandlerTraits::NONE,
    )?;

    Ok(())
}

/// Returns the built-in assertion provider without loading a PJRT plugin.
#[inline]
pub(crate) fn assertion_runtime_provider() -> Arc<dyn RuntimeProvider> {
    Arc::new(AssertionRuntimeProvider)
}

/// Built-in platform admission and registration for host runtime assertions.
struct AssertionRuntimeProvider;

impl RuntimeProvider for AssertionRuntimeProvider {
    fn identifier(&self) -> &str {
        ASSERT_CUSTOM_CALL_TARGET
    }

    fn initialize(
        &self,
        client: &'static Client<'static>,
        requirement: &RuntimeRequirement,
    ) -> Result<Arc<dyn RuntimeExtension>, Error> {
        requirement.validate_builtin(self.identifier())?;
        ensure_assertion_handler_is_registered(client)?;
        Ok(Arc::new(AssertionRuntime))
    }
}

/// Assertion callbacks require registration but no per invocation user data.
struct AssertionRuntime;

impl RuntimeExtension for AssertionRuntime {}

// TODO(eaplatanios): Review from here onwards.

/// Memory location of the scalar buffers passed to one assertion callback.
#[derive(Copy, Clone)]
enum AssertionBufferMemory {
    /// CPU buffers that the callback can read directly.
    Host,

    /// Device buffers read back through the stream of the invocation with the driver of its platform.
    Device(DeviceDriver, FfiStream),
}

/// Validates the extent inputs of a complete output signature against the static extents to which type inference
/// refined their declared dynamic axes. An exact input of a shared dimension identity refines every occurrence of that
/// identity, so a symbolic input of another occurrence must equal the refined extent at runtime. This emits one
/// assertion per distinct pair of input value and expected extent, and none for inputs whose exact extent already
/// proves it. Axes that remain dynamic need no check, because distinct values that share a symbolic identity are equal
/// by construction. Each internal identity has a single defining value (i.e., the type identity signature of a
/// [`Region`](ryft_core::Region) rejects a second definition) and entry refinements validate identities shared by
/// boundary inputs. Returns the conjunction of the emitted predicates, when there are any, so that foreign call
/// consumers can gate their invocation on it.
///
/// # Parameters
///
///   - `declared_types`: Declared output types, which consume one extent input per dynamic axis, in axis order.
///   - `input_values`: Compact extent inputs of the declared dynamic axes.
///   - `input_types`: Dimension types of `input_values`.
///   - `output_types`: Refined output types, which must have the ranks of `declared_types`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn lower_output_extent_validation<'b, 'c: 'b, 't: 'c>(
    declared_types: &[ArrayType],
    input_values: &[ValueRef<'b, 'c, 't>],
    input_types: &[Type],
    output_types: &[ArrayType],
    effect_tokens: &mut EffectTokens<'b, 'c, 't>,
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<Option<ValueRef<'b, 'c, 't>>, Error> {
    let checks = output_extent_checks(declared_types, input_types, output_types)?;
    check_count!("input", input_values, input_types.len(), ProgramError);

    let mut checked = Vec::new();
    let mut validation = None;
    for (index, variable, extent) in checks {
        let value = input_values[index];
        if checked.contains(&(value, extent)) {
            continue;
        }

        checked.push((value, extent));

        let expected = lower_index_constant(extent, block, location)?;
        let predicate = ComparisonDirection::Equal.lower_comparison(value, expected, block, location)?;
        lower_assert(
            &format!("input dimension `{variable}` expected {extent}"),
            &[variable.to_string()],
            None,
            &[ArrayType::scalar(DataType::Boolean), ArrayType::scalar(DataType::I64)],
            &[predicate, value],
            effect_tokens,
            block,
            mlir_context,
            location,
        )?;

        validation = Some(match validation {
            None => predicate,
            Some(previous) => {
                block.append_operation(stable_hlo::and(previous, predicate, location)?)?.result(0)?.as_ref()
            }
        });
    }

    Ok(validation)
}

/// Returns `true` if lowering an operation whose complete output signature declares `declared_types` emits runtime
/// assertions that validate its extent inputs, as [`lower_output_extent_validation`] does. Such assertions are effects
/// that lowering synthesizes, because the operation itself declares none, so the enclosing scopes must thread their
/// tokens, as [`lowered_effect_classes`](crate::operations::control_flow::lowered_effect_classes) reports. An
/// instruction with fewer inputs than the declared dynamic axes does not size them with extent inputs (e.g., a
/// homogeneous array constructor), so lowering validates nothing for it.
///
/// # Parameters
///
///   - `declared_types`: Declared output types, which consume one extent input per dynamic axis, in axis order.
///   - `input_types`: Types of all instruction inputs, which end with the extent inputs of the declared dynamic axes.
///   - `output_types`: Refined output types, which correspond to `declared_types`.
pub(crate) fn validates_output_extents(
    declared_types: &[ArrayType],
    input_types: &[Type],
    output_types: &[Type],
) -> Result<bool, Error> {
    let dynamic_count = declared_types
        .iter()
        .flat_map(|r#type| r#type.shape().dimensions())
        .filter_map(Dimension::variable)
        .count();

    let Some(extent_offset) = input_types.len().checked_sub(dynamic_count) else {
        return Ok(false);
    };

    let output_types = output_types
        .iter()
        .map(|r#type| <&ArrayType>::try_from(r#type).cloned())
        .collect::<Result<Vec<_>, _>>()?;

    Ok(!output_extent_checks(declared_types, &input_types[extent_offset..], &output_types)?.is_empty())
}

/// Lowers the runtime check of a [`GuardOperation`] over `values`, whose actual types are `actual_types`, against
/// the guard's `declared_types` using [`lower_type_relationship_checks`].
///
/// Ordered assertions and ordered I/O normally use independent token chains. A guard instead joins the assertion
/// token into the ordered I/O chain, so every later ordered I/O effect is ordered after its check and after every
/// earlier assertion on that chain, exactly as the input validation that it replaces precedes the region. This
/// includes the ordered I/O effects inside the region whose input the guard checks, and it also applies to a guard
/// that emits no check of its own because its declarations are proven. Ordinary assertions keep their independent
/// chain.
///
/// # Parameters
///
///   - `boundary`: Diagnostic name of the guarded boundary.
///   - `declared_types`: Declared types of the guarded members.
///   - `values`: Lowered values of the guarded members.
///   - `actual_types`: Actual types of `values`, which refine `declared_types`.
pub(crate) fn lower_guard<'b, 'c: 'b, 't: 'c>(
    boundary: &str,
    declared_types: &[Type],
    values: &[ValueRef<'b, 'c, 't>],
    actual_types: &[Type],
    effect_tokens: &mut EffectTokens<'b, 'c, 't>,
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<(), Error> {
    let guarded = lower_type_relationship_checks(
        GUARD_OPERATION_NAME,
        &format!("at the entry of `{boundary}`"),
        declared_types,
        values,
        actual_types,
        effect_tokens,
        block,
        mlir_context,
        location,
    )?;

    // Later ordered I/O of both ordered I/O classes, which share one token slot, follows the check, because the
    // assertion token joins the I/O chain. Every scope that threads the assertion token also threads that chain, as
    // `EffectClassesExtension::threaded_token_classes` guarantees. A guard that emits no check still joins the
    // assertions that precede it, since its ordered effect follows them. Unordered effects have no token and are not
    // ordered after the check.
    let assertion = if guarded {
        Some(effect_tokens.get_or_create(EffectClass::OrderedAssertion, block, location)?)
    } else {
        effect_tokens.get(EffectClass::OrderedAssertion)
    };

    if let Some(assertion) = assertion {
        let joined = match effect_tokens.get(EffectClass::OrderedIo) {
            Some(io) => block.append_operation(stable_hlo::after_all(&[io, assertion], location)?)?.result(0)?.as_ref(),
            None => assertion,
        };
        effect_tokens.set(EffectClass::OrderedIo, joined);
    }

    Ok(())
}

/// Lowers runtime assertions that `values`, whose actual types are `actual_types`, satisfy the relationships that
/// `declared_types` express, and returns whether it emitted any. Every occurrence of a declared dimension identity
/// (e.g., an array axis or a first-class dimension member) is observed as an `i64` extent, which is static when its
/// actual type fixes it and read at runtime otherwise, and an assertion requires each occurrence to equal the first. A
/// declared static extent whose actual dimension is symbolic is asserted to be that extent. Pairs that are both static
/// were already checked when the instruction was typed and emit nothing. Actual dimensions with proven equal extents
/// share one observation even across different values. The assertions advance only the ordered assertion chain.
///
/// # Parameters
///
///   - `operation`: Name of the operation that owns the assertions, reported when a pair of types cannot be checked.
///   - `site`: Description of where the relationships must hold, appended to the diagnostics (e.g., ``in `cast` ``).
///   - `declared_types`: Declared types that express the relationships.
///   - `values`: Lowered values whose runtime extents must satisfy them.
///   - `actual_types`: Actual types of `values`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn lower_type_relationship_checks<'b, 'c: 'b, 't: 'c>(
    operation: &str,
    site: &str,
    declared_types: &[Type],
    values: &[ValueRef<'b, 'c, 't>],
    actual_types: &[Type],
    effect_tokens: &mut EffectTokens<'b, 'c, 't>,
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<bool, Error> {
    check_count!("input", values, declared_types.len(), ProgramError);
    check_count!("input", actual_types, declared_types.len(), ProgramError);

    let mut checked = false;
    let mut lower_check = |expected: ValueRef<'b, 'c, 't>,
                           actual: ValueRef<'b, 'c, 't>,
                           message: String,
                           effect_tokens: &mut EffectTokens<'b, 'c, 't>,
                           block: &mut BlockRef<'b, 'c, 't>|
     -> Result<(), Error> {
        let predicate = ComparisonDirection::Equal.lower_comparison(actual, expected, block, location)?;
        lower_assert(
            &message,
            &["expected".to_string(), "actual".to_string()],
            None,
            &[ArrayType::scalar(DataType::Boolean), ArrayType::scalar(DataType::I64), ArrayType::scalar(DataType::I64)],
            &[predicate, expected, actual],
            effect_tokens,
            block,
            mlir_context,
            location,
        )?;

        checked = true;

        Ok(())
    };

    // Keep a runtime extent's original input and optional array axis until a real comparison needs it. Source and
    // output declarations can observe the same axis twice, or different values can carry the same actual identity.
    // Retain those actual dimensions so proven equalities require neither a query nor a host callback.
    let mut occurrences =
        Vec::<(&DimensionVariable, &Dimension, Result<usize, (ValueRef<'b, 'c, 't>, Option<usize>)>)>::new();
    let mut static_checks = Vec::<(usize, &Dimension, (ValueRef<'b, 'c, 't>, Option<usize>))>::new();
    for ((declared, &value), actual) in declared_types.iter().zip(values).zip(actual_types) {
        match (declared, actual) {
            (Type::Array(declared), Type::Array(actual)) if declared.rank() == actual.rank() => {
                for (axis, (declared, actual)) in
                    declared.shape().dimensions().iter().zip(actual.shape().dimensions()).enumerate()
                {
                    match (declared, actual.bounds().extent()) {
                        (Dimension::Dynamic(variable), extent) => {
                            occurrences.push((variable, actual, extent.ok_or((value, Some(axis)))));
                        }
                        (Dimension::Static(_), Some(_)) => {}
                        (Dimension::Static(expected), None) => {
                            if static_checks.iter().any(|(extent, dimension, observed)| {
                                extent == expected
                                    && (*observed == (value, Some(axis)) || dimension.has_equal_extents(actual))
                            }) {
                                continue;
                            }

                            static_checks.push((*expected, actual, (value, Some(axis))));

                            let runtime = value.widen_dimension_to_i64(axis, block, location)?;
                            let expected = lower_index_constant(*expected, block, location)?;
                            let message = format!("input dimension `{actual}` must have the declared extent {site}");
                            lower_check(expected, runtime, message, effect_tokens, block)?;
                        }
                    }
                }
            }
            (Type::Dimension(declared), Type::Dimension(actual)) => {
                match (declared.variable(), declared.extent(), actual.extent()) {
                    (Some(variable), _, extent) => {
                        occurrences.push((variable, actual.dimension(), extent.ok_or((value, None))));
                    }
                    (None, Some(expected), None) => {
                        if static_checks.iter().any(|(extent, dimension, observed)| {
                            *extent == expected
                                && (*observed == (value, None) || dimension.has_equal_extents(actual.dimension()))
                        }) {
                            continue;
                        }

                        static_checks.push((expected, actual.dimension(), (value, None)));

                        let expected = lower_index_constant(expected, block, location)?;
                        let message =
                            format!("input dimension `{}` must have the declared extent {site}", actual.dimension());
                        lower_check(expected, value, message, effect_tokens, block)?;
                    }
                    (None, _, _) => {}
                }
            }
            (declared, actual) => {
                return Err(Error::Lowering(LoweringError::UnsupportedOperation {
                    operation: operation.to_string(),
                    reason: format!(
                        "`{operation}` cannot check actual type `{actual}` against declared type `{declared}` {site}",
                    ),
                }));
            }
        }
    }

    let mut comparisons = Vec::<(usize, usize)>::new();
    let equivalent = |left: usize, right: usize| {
        occurrences[left].2 == occurrences[right].2 || occurrences[left].1.has_equal_extents(occurrences[right].1)
    };

    for (index, (variable, dimension, extent)) in occurrences.iter().enumerate() {
        let Some(first_index) = occurrences[..index].iter().position(|(previous, _, _)| previous == variable) else {
            continue;
        };

        let first = &occurrences[first_index].2;
        if (first.is_ok() && extent.is_ok())
            || static_checks.iter().any(|(expected, actual, observed)| {
                (first.as_ref().is_ok_and(|extent| extent == expected)
                    && (*extent == Err(*observed) || dimension.has_equal_extents(actual)))
                    || (extent.as_ref().is_ok_and(|extent| extent == expected)
                        && (*first == Err(*observed) || occurrences[first_index].1.has_equal_extents(actual)))
            })
            || occurrences[..index].iter().any(|(previous, actual, observed)| {
                previous == variable && (observed == extent || dimension.has_equal_extents(actual))
            })
            || comparisons.iter().any(|&(left, right)| {
                (equivalent(left, first_index) && equivalent(right, index))
                    || (equivalent(right, first_index) && equivalent(left, index))
            })
        {
            continue;
        }

        let lower_extent = |extent: &Result<usize, (ValueRef<'b, 'c, 't>, Option<usize>)>,
                            block: &mut BlockRef<'b, 'c, 't>| match extent {
            Ok(extent) => lower_index_constant(*extent, block, location),
            Err((value, None)) => Ok::<_, Error>(*value),
            Err((value, Some(axis))) => value.widen_dimension_to_i64(*axis, block, location),
        };

        let expected = lower_extent(first, block)?;
        let actual = lower_extent(extent, block)?;
        let message = format!("input dimension `{variable}` must have one extent {site}");
        lower_check(expected, actual, message, effect_tokens, block)?;

        comparisons.push((first_index, index));
    }

    Ok(checked)
}

/// Makes every returned value depend on all the supplied value producers and the optional assertion token. A single
/// barrier carries tensors and tokens together, so even conversions of otherwise unchanged values follow the check,
/// and a cast that carries a proof cannot discard the dependencies of its witnesses. The original effect token remains
/// the current token of the ordered effect chain, and the barrier only supplies dependencies to its value consumers.
pub(crate) fn lower_dependency_barrier<'b, 'c: 'b, 't: 'c>(
    values: &[ValueRef<'b, 'c, 't>],
    assertion_token: Option<ValueRef<'b, 'c, 't>>,
    block: &mut BlockRef<'b, 'c, 't>,
    location: LocationRef<'c, 't>,
) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
    if values.is_empty() || (values.len() == 1 && assertion_token.is_none()) {
        return Ok(values.to_vec());
    }

    let inputs = values.iter().copied().chain(assertion_token).collect::<Vec<_>>();
    let barrier = block.append_operation(stable_hlo::optimization_barrier(&inputs, location)?)?;

    (0..values.len()).map(|index| Ok(barrier.result(index)?.as_ref())).collect()
}

/// Returns the checks that [`lower_output_extent_validation`] emits before deduplicating them by input value. Each
/// check covers one extent input of a declared dynamic axis whose refined output extent its own type does not prove,
/// and consists of its index among the `input_types` of the extent inputs, the declared identity of its axis, and the
/// refined extent.
fn output_extent_checks<'o>(
    declared_types: &'o [ArrayType],
    input_types: &[Type],
    output_types: &[ArrayType],
) -> Result<Vec<(usize, &'o DimensionVariable, usize)>, Error> {
    check_count!("output", output_types, declared_types.len(), ProgramError);

    let dynamic_count = declared_types
        .iter()
        .flat_map(|r#type| r#type.shape().dimensions())
        .filter_map(Dimension::variable)
        .count();
    check_count!("input", input_types, dynamic_count, ProgramError);

    let mut checks = Vec::new();
    let dimensions = declared_types
        .iter()
        .zip(output_types)
        .flat_map(|(declared, output)| declared.shape().dimensions().iter().zip(output.shape().dimensions()))
        .filter_map(|(declared, output)| declared.variable().map(|variable| (variable, output)));
    for ((variable, output), (index, input_type)) in dimensions.zip(input_types.iter().enumerate()) {
        let input_type = <&DimensionType>::try_from(input_type)?;
        if let Dimension::Static(extent) = *output
            && input_type.extent() != Some(extent)
        {
            checks.push((index, variable, extent));
        }
    }

    Ok(checks)
}

/// Emits an assertion with a literal message and named observations. Bounded element reports carry logical
/// extents. Diagnostic buffers retain their element types, except that one-bit and other sub-byte integers widen to
/// byte-wide integers of the same signedness, so every observation reaches the callback without a lossy conversion.
#[allow(clippy::too_many_arguments)]
fn lower_assert<'b, 'c: 'b, 't: 'c>(
    message: &str,
    labels: &[String],
    failure_limit: Option<NonZeroUsize>,
    input_types: &[ArrayType],
    input_values: &[ValueRef<'b, 'c, 't>],
    effect_tokens: &mut EffectTokens<'b, 'c, 't>,
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<(), Error> {
    check_count!("input", input_values, labels.len() + 1, ProgramError);
    check_count!("input", input_types, input_values.len(), ProgramError);

    let labels = labels.iter().map(String::as_str).collect::<Vec<_>>();
    let assertion = match failure_limit {
        Some(failure_limit) => {
            Assertion::Elements { message, labels, failure_limit, predicate_rank: input_types[0].rank() }
        }
        None => Assertion::Generic { message, labels },
    };

    // Observe one-bit and other sub-byte integers through byte-wide carriers. The shared `i1` carrier would otherwise
    // reach the handler as a predicate buffer, and FFI buffers do not describe backend sub-byte packing.
    let mut arguments = input_values.to_vec();
    for (value, input_type) in arguments[1..].iter_mut().zip(&input_types[1..]) {
        let data_type = input_type.data_type();
        let carrier = match data_type {
            DataType::I1 | DataType::I2 | DataType::I4 => DataType::I8,
            DataType::U1 | DataType::U2 | DataType::U4 => DataType::U8,
            _ => continue,
        };

        let tensor_type = input_type.clone().with_data_type(carrier).lower(mlir_context, location)?;
        let converted = block.append_operation(stable_hlo::convert(*value, tensor_type, location)?)?;
        *value = converted.result(0)?.as_ref();

        if data_type == DataType::I1 {
            let signed = block.append_operation(stable_hlo::negate(*value, location)?)?;
            *value = signed.result(0)?.as_ref();
        }
    }

    if failure_limit.is_some() {
        for axis in 0..input_types[0].rank() {
            arguments.push(input_values[0].widen_dimension_to_i64(axis, block, location)?);
        }

        // XLA custom calls require static physical carriers, and the separately captured logical extents exclude
        // padding.
        for (value, input_type) in arguments.iter_mut().zip(input_types) {
            let data_type = match input_type.data_type() {
                DataType::I1 | DataType::I2 | DataType::I4 => DataType::I8,
                DataType::U1 | DataType::U2 | DataType::U4 => DataType::U8,
                data_type => data_type,
            };

            *value = input_type.clone().with_data_type(data_type).lower_padded_physical_storage(
                *value,
                PhysicalStoragePadding::Constant(0.0),
                block,
                mlir_context,
                location,
            )?;
        }
    }

    assertion.lower(arguments[0], &arguments[1..], effect_tokens, block, location)
}

/// Lowers a [`GuardOperation`] instruction by emitting its check with [`lower_guard`], making every output depend on
/// the check, and converting each input's shape with [`TypeLoweringExtension::lower_cast`]. The conversions
/// only re-describe values that the check has related, including outputs that narrow some axes and give others a
/// [retained](GuardOperation::retained_identities) identity. Guards preserve their inputs' layout and sharding.
fn lower_guard_with_outputs<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
    context: &mut LoweringContext<'b, 'c, 't, O>,
    boundary: &str,
    declared_types: &[Type],
    input_values: &[ValueRef<'b, 'c, 't>],
    input_types: &[Type],
    output_types: &[Type],
) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
    check_count!("output", output_types, input_values.len(), ProgramError);

    let (mut block, mlir_context, location) = (context.block(), context.mlir_context(), context.location());
    lower_guard(
        boundary,
        declared_types,
        input_values,
        input_types,
        context.effect_tokens_mut(),
        &mut block,
        mlir_context,
        location,
    )?;

    let values =
        lower_dependency_barrier(input_values, context.effect_tokens().ordered_assertion(), &mut block, location)?;

    values
        .iter()
        .zip(input_types)
        .zip(output_types)
        .map(|((&value, input_type), output_type)| {
            input_type.lower_cast(value, output_type, &mut block, mlir_context, location)
        })
        .collect()
}

/// XLA FFI handler for [`ASSERT_CUSTOM_CALL_TARGET`] custom calls whose operands live in host memory.
unsafe extern "C" fn handle_assertion_for_host(call_frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
    // SAFETY: XLA passes a call frame that it owns and keeps valid for the duration of this invocation.
    unsafe { handle_assertion_for_memory(call_frame, |_| Ok(AssertionBufferMemory::Host)) }
}

/// XLA FFI handler for [`ASSERT_CUSTOM_CALL_TARGET`] custom calls whose operands live in CUDA device memory.
unsafe extern "C" fn handle_assertion_for_cuda(call_frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
    // SAFETY: XLA passes a call frame that it owns and keeps valid for the duration of this invocation, and the
    // stream that the call frame context returns stays valid for the same duration.
    unsafe {
        handle_assertion_for_memory(call_frame, |call_frame| {
            Ok(AssertionBufferMemory::Device(DeviceDriver::Cuda, call_frame.context()?.stream()?))
        })
    }
}

/// XLA FFI handler for [`ASSERT_CUSTOM_CALL_TARGET`] custom calls whose operands live in ROCm device memory.
unsafe extern "C" fn handle_assertion_for_rocm(call_frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
    // SAFETY: XLA keeps the call frame and its HIP stream valid for the duration of this invocation.
    unsafe {
        handle_assertion_for_memory(call_frame, |call_frame| {
            Ok(AssertionBufferMemory::Device(DeviceDriver::Rocm, call_frame.context()?.stream()?))
        })
    }
}

/// Decodes one XLA FFI invocation and evaluates it using the memory location returned by `memory`. Failures are
/// returned to XLA as FFI errors, and the effect callback guard is held for the whole invocation.
///
/// # Safety
///
/// `call_frame` must be the call frame that XLA passed to the invoking handler, and it must remain valid until this
/// function returns. Its buffers must reside in the memory location that `memory` reports.
unsafe fn handle_assertion_for_memory(
    call_frame: *mut XLA_FFI_CallFrame,
    memory: impl FnOnce(&FfiCallFrame<'_>) -> Result<AssertionBufferMemory, FfiError>,
) -> *mut XLA_FFI_Error {
    let _callback_guard = EffectCallbackGuard::enter();

    // SAFETY: XLA owns the call frame and keeps it valid for the duration of the invocation.
    let Ok(call_frame) = (unsafe { FfiCallFrame::from_c_api(call_frame) }) else {
        return std::ptr::null_mut();
    };
    if call_frame.register_metadata(FfiTypeId::default()) || call_frame.stage() != FfiExecutionStage::Execution {
        return std::ptr::null_mut();
    }

    let Ok(api) = call_frame.api() else {
        return std::ptr::null_mut();
    };
    let result = memory(&call_frame).and_then(|memory| {
        let mut buffers = Vec::new();
        for input in call_frame.inputs() {
            let FfiInput::Buffer { buffer } = input?;
            if buffer.element_type() != FfiBufferType::Token {
                buffers.push(buffer);
            }
        }

        if buffers.is_empty() {
            return Err(FfiError::invalid_argument(format!(
                "expected the `{ASSERT_CUSTOM_CALL_TARGET}` custom call to receive a predicate",
            )));
        }

        match Assertion::from_call_frame(&call_frame)? {
            Assertion::Generic { message, labels } => {
                if buffers.len() - 1 != labels.len() {
                    return Err(FfiError::invalid_argument(
                        "assertion diagnostic label count does not match its inputs",
                    ));
                }

                if scalar_predicate(&buffers[0], memory)? {
                    return Ok(());
                }

                let observations =
                    labels.into_iter().map(str::to_owned).zip(scalar_observations(&buffers[1..], memory)?).collect();

                Err(FfiError::invalid_argument(
                    AssertionError::Failed { message: message.to_owned(), observations }.to_string(),
                ))
            }
            Assertion::Elements { message, labels, failure_limit, predicate_rank } => {
                let (count, rank, limit) = (labels.len(), predicate_rank, failure_limit.get());
                if count.checked_add(rank).and_then(|count| count.checked_add(1)) != Some(buffers.len()) {
                    return Err(FfiError::invalid_argument("assertion element metadata does not match its inputs"));
                }

                let predicate = &buffers[0];
                if predicate.element_type() != FfiBufferType::Predicate || predicate.rank() != rank {
                    return Err(FfiError::invalid_argument("assertion predicate has an invalid type or rank"));
                }

                // SAFETY: Reading the data pointers of buffers in the current call frame does not dereference them, and
                // `buffer_bytes` reads them only with the validated sizes recorded next to them.
                let mut sources = vec![(unsafe { predicate.data() }, buffer_element_count(predicate)?)];
                for buffer in &buffers[1 + count..] {
                    if buffer.element_type() != FfiBufferType::I64 || buffer.rank() != 0 {
                        return Err(FfiError::invalid_argument(
                            "assertion logical extents must be rank-0 `i64` buffers",
                        ));
                    }

                    // SAFETY: Reading the data pointer of a buffer in the current call frame does not dereference it.
                    sources.push((unsafe { buffer.data() }, size_of::<i64>()));
                }

                let bytes = buffer_bytes(&sources, memory)?;
                let extents = bytes[1..]
                    .iter()
                    .map(|bytes| {
                        let extent = bytes.as_slice().try_into().map_err(|_| {
                            FfiError::internal(format!(
                                "read an extent of the wrong size in `{ASSERT_CUSTOM_CALL_TARGET}`",
                            ))
                        })?;
                        usize::try_from(i64::from_ne_bytes(extent))
                            .map_err(|_| FfiError::invalid_argument("negative assertion logical extent"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;

                let exceeds = |logical: &usize, physical: &i64| {
                    usize::try_from(*physical).map_or(true, |physical| *logical > physical)
                };
                if extents.iter().zip(predicate.dimensions()).any(|(logical, physical)| exceeds(logical, physical)) {
                    return Err(FfiError::invalid_argument("assertion logical extent exceeds its physical buffer"));
                }

                let observations = &buffers[1..1 + count];
                let observation_sources = observations
                    .iter()
                    .map(|buffer| {
                        if buffer.rank() != 0
                            && (buffer.rank() != rank
                                || extents.iter().zip(buffer.dimensions()).any(|(logical, physical)| {
                                    exceeds(logical, physical)
                                }))
                        {
                            return Err(FfiError::invalid_argument(
                                "assertion observation shape does not contain its logical elements",
                            ));
                        }

                        let size = buffer_element_count(buffer)?
                            .checked_mul(observation_byte_count(buffer.element_type())?)
                            .ok_or_else(|| FfiError::invalid_argument("assertion observation byte count overflows"))?;

                        // SAFETY: Reading the data pointer from the current call frame does not dereference it.
                        Ok((unsafe { buffer.data() }, size))
                    })
                    .collect::<Result<Vec<_>, FfiError>>()?;

                let element_count = extents
                    .iter()
                    .try_fold(1usize, |count, extent| count.checked_mul(*extent))
                    .ok_or_else(|| FfiError::invalid_argument("assertion logical element count overflows"))?;

                let mut failed = Vec::new();
                let mut failure_count = 0;
                let mut index = vec![0; rank];
                for element in 0..element_count {
                    let mut remaining = element;
                    for axis in (0..rank).rev() {
                        index[axis] = remaining % extents[axis];
                        remaining /= extents[axis];
                    }

                    if bytes[0][element_offset(&index, predicate.dimensions())?] == 0 {
                        failure_count += 1;
                        if failed.len() < limit {
                            failed.push(index.clone());
                        }
                    }
                }

                if failure_count == 0 {
                    return Ok(());
                }

                // Read observations only once the predicate has a failing logical element.
                let bytes = buffer_bytes(&observation_sources, memory)?;
                let failures = failed
                    .into_iter()
                    .map(|index| {
                        let observations = labels
                            .iter()
                            .zip(observations)
                            .zip(&bytes)
                            .map(|((label, buffer), bytes)| {
                                let width = observation_byte_count(buffer.element_type())?;
                                let offset = if buffer.rank() == 0 {
                                    0
                                } else {
                                    element_offset(&index, buffer.dimensions())? * width
                                };
                                Ok((
                                    (*label).to_owned(),
                                    format_observation(buffer.element_type(), &bytes[offset..offset + width])?,
                                ))
                            })
                            .collect::<Result<Vec<_>, FfiError>>()?;

                        Ok(AssertionFailure { index, observations })
                    })
                    .collect::<Result<Vec<_>, FfiError>>()?;

                let omitted = failure_count - failures.len();
                Err(FfiError::invalid_argument(
                    AssertionError::FailedElements { message: message.to_owned(), failures, omitted }.to_string(),
                ))
            }
            Assertion::Bounds { dimension, bounds } => {
                if buffers.len() != 2 {
                    return Err(FfiError::invalid_argument(
                        "dimension conversion assertion requires one observed extent",
                    ));
                }

                if scalar_predicate(&buffers[0], memory)? {
                    return Ok(());
                }

                // An unsigned 64-bit scalar arrives as its `u64` value, which can exceed the `i64` range.
                let indices = scalar_indices(&[&buffers[1]], memory)?;
                let [value] = indices[..] else { unreachable!() };

                Err(FfiError::invalid_argument(format!(
                    "`{DIMENSION_FROM_SCALAR_OPERATION_NAME}` failed: input dimension `{dimension}` = {value} is \
                     outside its declared bounds {bounds}",
                )))
            }
            Assertion::Reshape { input_rank } => {
                let extents = scalar_extents(&buffers[1..], memory)?;
                if input_rank > extents.len() {
                    return Err(FfiError::invalid_argument(
                        "reshape assertion input rank exceeds the number of extents",
                    ));
                }

                let (input, output) = extents.split_at(input_rank);
                let product = |extents: &[i64]| {
                    if extents.iter().any(|extent| *extent < 0) {
                        return Err(FfiError::invalid_argument(format!(
                            "`{RESHAPE_OPERATION_NAME}` dimensions must be nonnegative",
                        )));
                    }

                    // A zero-sized axis makes the product zero even if other factors would overflow independently.
                    if extents.contains(&0) {
                        return Ok(0i64);
                    }

                    extents.iter().try_fold(1i64, |product, extent| product.checked_mul(*extent)).ok_or_else(|| {
                        FfiError::invalid_argument(format!(
                            "`{RESHAPE_OPERATION_NAME}` element count overflows the portable dimension range",
                        ))
                    })
                };

                let input_count = product(input)?;
                let output_count = product(output)?;
                if input_count == output_count {
                    Ok(())
                } else {
                    Err(FfiError::invalid_argument(format!(
                        "`{RESHAPE_OPERATION_NAME}` changes the number of elements from {input_count} to {output_count}",
                    )))
                }
            }
            Assertion::Pad { axis, low, high, interior } => {
                if buffers.len() != 3 {
                    return Err(FfiError::invalid_argument("padding assertion requires input and output extents"));
                }

                let extents = scalar_extents(&buffers[1..], memory)?;
                let [input, output] = extents[..] else { unreachable!() };

                // Compute the extent in wide signed arithmetic before checking the native dimension range.
                if input < 0 || output < 0 {
                    return Err(FfiError::invalid_argument(format!(
                        "`{PAD_OPERATION_NAME}` dimensions must be nonnegative on axis {axis}",
                    )));
                }

                let expected = i128::from(input.saturating_sub(1).max(0))
                    .checked_mul(interior as i128)
                    .and_then(|value| value.checked_add(i128::from(input)))
                    .and_then(|value| value.checked_add(i128::from(low)))
                    .and_then(|value| value.checked_add(i128::from(high)))
                    .ok_or_else(|| {
                        FfiError::invalid_argument(format!(
                            "`{PAD_OPERATION_NAME}` result extent arithmetic overflows on axis {axis}",
                        ))
                    })?;

                if expected < 0 {
                    return Err(FfiError::invalid_argument(format!(
                        "`{PAD_OPERATION_NAME}` output size is negative ({expected}) on axis {axis}",
                    )));
                }

                if expected > i128::from(i32::MAX) {
                    return Err(FfiError::invalid_argument(format!(
                        "`{PAD_OPERATION_NAME}` result extent {expected} is outside the native dimension range on \
                         axis {axis}",
                    )));
                }

                if expected != i128::from(output) {
                    return Err(FfiError::invalid_argument(format!(
                        "`{PAD_OPERATION_NAME}` output axis {axis} has extent {expected}, but its explicit extent \
                         input is {output}",
                    )));
                }

                Ok(())
            }
            Assertion::Concatenate { axis } => {
                // Concatenation is variadic, so its callback recomputes the checked sum from every input extent instead
                // of relying on a fixed-arity predicate produced in StableHLO.
                if buffers.len() < 3 {
                    return Err(FfiError::invalid_argument(format!(
                        "expected the `{ASSERT_CUSTOM_CALL_TARGET}` concatenate assertion to receive a result extent \
                         and at least one input extent",
                    )));
                }

                let extents = scalar_extents(&buffers[1..], memory)?;
                let (actual, input_extents) = (extents[0], &extents[1..]);
                let expected = input_extents
                    .iter()
                    .try_fold(0i64, |sum, extent| sum.checked_add(*extent))
                    .ok_or_else(|| {
                        FfiError::invalid_argument(format!(
                            "`{CONCATENATE_OPERATION_NAME}` input axis {axis} extent sum overflows the portable \
                             dimension range",
                        ))
                    })?;

                if expected == actual {
                    Ok(())
                } else {
                    Err(FfiError::invalid_argument(format!(
                        "`{CONCATENATE_OPERATION_NAME}` result extent must equal the sum of input axis {axis} \
                         extents; expected {expected} but got {actual}",
                    )))
                }
            }
            Assertion::DynamicSlice { axis, stride } => {
                if buffers.len() != 4 {
                    return Err(FfiError::invalid_argument(format!(
                        "expected the `{ASSERT_CUSTOM_CALL_TARGET}` `{DYNAMIC_SLICE_OPERATION_NAME}` assertion to \
                         receive the input extent, start, and size",
                    )));
                }

                // An unsigned array start arrives as its `u64` value, which can exceed the `i64` extents.
                if buffers[1].element_type() != FfiBufferType::I64 || buffers[3].element_type() != FfiBufferType::I64 {
                    return Err(FfiError::invalid_argument(format!(
                        "expected the `{ASSERT_CUSTOM_CALL_TARGET}` `{DYNAMIC_SLICE_OPERATION_NAME}` input extent \
                         and size to be `i64` buffers",
                    )));
                }

                let indices = scalar_indices(&[&buffers[1], &buffers[2], &buffers[3]], memory)?;
                let [input_size, start, size] = indices[..] else { unreachable!() };

                // Match the eager span and limit arithmetic in `usize`. A negative size can only come from a
                // malformed call frame, since dimension values are nonnegative.
                let size = usize::try_from(size).map_err(|_| {
                    FfiError::invalid_argument(format!(
                        "`{DYNAMIC_SLICE_OPERATION_NAME}` size {size} is negative on axis {axis}",
                    ))
                })?;

                let span = if size == 0 {
                    0
                } else {
                    size.checked_sub(1)
                        .and_then(|size| size.checked_mul(stride))
                        .and_then(|span| span.checked_add(1))
                        .ok_or_else(|| {
                            FfiError::invalid_argument(format!(
                                "`{DYNAMIC_SLICE_OPERATION_NAME}` span overflows `usize` on axis {axis}",
                            ))
                        })?
                };

                // Dimension starts are never negative, but array starts can be.
                let start = usize::try_from(start).map_err(|_| {
                    FfiError::invalid_argument(format!(
                        "`{DYNAMIC_SLICE_OPERATION_NAME}` start {start} is out of bounds for input axis {axis} \
                         extent {input_size}",
                    ))
                })?;

                let limit = start.checked_add(span).ok_or_else(|| {
                    FfiError::invalid_argument(format!(
                        "`{DYNAMIC_SLICE_OPERATION_NAME}` limit overflows `usize` on axis {axis}",
                    ))
                })?;

                if usize::try_from(input_size).map_or(true, |input_size| limit > input_size) {
                    return Err(FfiError::invalid_argument(format!(
                        "`{DYNAMIC_SLICE_OPERATION_NAME}` limit {limit} exceeds input axis {axis} extent {input_size}",
                    )));
                }

                Ok(())
            }
            Assertion::Arithmetic { operation, left, right } => {
                if buffers.len() != 3 {
                    return Err(FfiError::invalid_argument(format!(
                        "expected the `{ASSERT_CUSTOM_CALL_TARGET}` arithmetic assertion to receive two extents",
                    )));
                }

                let extents = scalar_extents(&buffers[1..], memory)?;
                let [left_extent, right_extent] = extents[..] else { unreachable!() };

                operation.validate(left, left_extent, right, right_extent).map_err(FfiError::invalid_argument)
            }
        }
    });

    match result {
        Ok(()) => std::ptr::null_mut(),
        // SAFETY: The call frame's API is valid for the invocation. XLA takes ownership of the returned error.
        Err(error) => unsafe { error.to_c_api(api) },
    }
}

/// Returns a checked physical element count for an assertion buffer.
fn buffer_element_count(buffer: &FfiBuffer<'_>) -> Result<usize, FfiError> {
    buffer.dimensions().iter().try_fold(1usize, |count, extent| {
        usize::try_from(*extent)
            .ok()
            .and_then(|extent| count.checked_mul(extent))
            .ok_or_else(|| FfiError::invalid_argument("invalid assertion buffer dimensions"))
    })
}

/// Reads validated buffers together, using a single stream synchronization for device memory.
fn buffer_bytes(
    sources: &[(*mut std::ffi::c_void, usize)],
    memory: AssertionBufferMemory,
) -> Result<Vec<Vec<u8>>, FfiError> {
    if sources.iter().any(|(source, size)| source.is_null() && *size != 0) {
        return Err(FfiError::invalid_argument(format!(
            "encountered a null scalar buffer in `{ASSERT_CUSTOM_CALL_TARGET}`",
        )));
    }

    if sources.iter().any(|(_, size)| *size > isize::MAX as usize) {
        return Err(FfiError::invalid_argument(format!(
            "`{ASSERT_CUSTOM_CALL_TARGET}` buffer exceeds the maximum slice length",
        )));
    }

    match memory {
        AssertionBufferMemory::Host => Ok(sources
            .iter()
            .map(|(source, size)| {
                // SAFETY: Callers validate buffer types and sizes, and XLA owns these invocation-scoped addresses.
                if *size == 0 {
                    Vec::new()
                } else {
                    unsafe { std::slice::from_raw_parts(source.cast::<u8>(), *size).to_vec() }
                }
            })
            .collect::<Vec<_>>()),
        AssertionBufferMemory::Device(driver, stream) => {
            // SAFETY: Callers validate the device buffer sizes, XLA keeps the device allocation of every operand and
            // the stream of this invocation alive while the handler runs, and an empty buffer is never read.
            unsafe { driver.copy_to_host(stream, sources) }
        }
    }
}

/// Returns the byte width of a supported assertion observation.
fn observation_byte_count(r#type: FfiBufferType) -> Result<usize, FfiError> {
    match r#type {
        FfiBufferType::Predicate
        | FfiBufferType::I1
        | FfiBufferType::I2
        | FfiBufferType::I4
        | FfiBufferType::U1
        | FfiBufferType::U2
        | FfiBufferType::U4
        | FfiBufferType::I8
        | FfiBufferType::U8 => Ok(1),
        FfiBufferType::I16 | FfiBufferType::U16 | FfiBufferType::F16 | FfiBufferType::BF16 => Ok(2),
        FfiBufferType::I32 | FfiBufferType::U32 | FfiBufferType::F32 => Ok(4),
        FfiBufferType::I64 | FfiBufferType::U64 | FfiBufferType::F64 => Ok(8),
        _ => Err(FfiError::invalid_argument(format!("unsupported assertion observation type `{type}`"))),
    }
}

/// Computes the row-major offset of a logical element in a physical assertion buffer.
fn element_offset(index: &[usize], dimensions: &[i64]) -> Result<usize, FfiError> {
    if index.len() != dimensions.len() {
        return Err(FfiError::invalid_argument("assertion element index rank does not match its buffer"));
    }

    index.iter().zip(dimensions).try_fold(0usize, |offset, (index, extent)| {
        let extent =
            usize::try_from(*extent).map_err(|_| FfiError::invalid_argument("negative assertion buffer extent"))?;
        if *index >= extent {
            return Err(FfiError::invalid_argument("assertion element index exceeds its physical buffer"));
        }

        offset
            .checked_mul(extent)
            .and_then(|offset| offset.checked_add(*index))
            .ok_or_else(|| FfiError::invalid_argument("assertion buffer offset overflows"))
    })
}

/// Renders the bytes of one scalar observation, which must have the width that [`observation_byte_count`] reports.
fn format_observation(r#type: FfiBufferType, bytes: &[u8]) -> Result<String, FfiError> {
    let width = observation_byte_count(r#type)?;
    if bytes.len() != width {
        return Err(FfiError::invalid_argument(format!(
            "expected a `{type}` assertion observation of {width} bytes but got {} bytes",
            bytes.len(),
        )));
    }

    // Every supported observation fits in eight bytes, whose prefix holds its native-endian representation.
    let mut value = [0u8; 8];
    value[..width].copy_from_slice(bytes);
    let byte = value[0];
    let two_bytes = [value[0], value[1]];
    let four_bytes = [value[0], value[1], value[2], value[3]];

    Ok(match r#type {
        FfiBufferType::Predicate => (byte != 0).to_string(),
        FfiBufferType::I1 => ((byte as i8) << 7 >> 7).to_string(),
        FfiBufferType::I2 => ((byte as i8) << 6 >> 6).to_string(),
        FfiBufferType::I4 => ((byte as i8) << 4 >> 4).to_string(),
        FfiBufferType::U1 => (byte & 1).to_string(),
        FfiBufferType::U2 => (byte & 3).to_string(),
        FfiBufferType::U4 => (byte & 15).to_string(),
        FfiBufferType::I8 => (byte as i8).to_string(),
        FfiBufferType::I16 => i16::from_ne_bytes(two_bytes).to_string(),
        FfiBufferType::I32 => i32::from_ne_bytes(four_bytes).to_string(),
        FfiBufferType::I64 => i64::from_ne_bytes(value).to_string(),
        FfiBufferType::U8 => byte.to_string(),
        FfiBufferType::U16 => u16::from_ne_bytes(two_bytes).to_string(),
        FfiBufferType::U32 => u32::from_ne_bytes(four_bytes).to_string(),
        FfiBufferType::U64 => u64::from_ne_bytes(value).to_string(),
        FfiBufferType::F16 => half::f16::from_bits(u16::from_ne_bytes(two_bytes)).to_f32().to_string(),
        FfiBufferType::BF16 => half::bf16::from_bits(u16::from_ne_bytes(two_bytes)).to_f32().to_string(),
        FfiBufferType::F32 => f32::from_ne_bytes(four_bytes).to_string(),
        FfiBufferType::F64 => f64::from_ne_bytes(value).to_string(),
        r#type => return Err(FfiError::invalid_argument(format!("unsupported assertion observation type `{type}`"))),
    })
}

/// Reads one rank-0 predicate buffer. The predicate of every assertion is read, so a host predicate is read in place
/// instead of being copied by [`buffer_bytes`].
fn scalar_predicate(buffer: &FfiBuffer<'_>, memory: AssertionBufferMemory) -> Result<bool, FfiError> {
    if buffer.element_type() != FfiBufferType::Predicate || buffer.rank() != 0 {
        return Err(FfiError::invalid_argument(format!(
            "expected the `{ASSERT_CUSTOM_CALL_TARGET}` predicate to be a rank-0 predicate buffer",
        )));
    }

    // SAFETY: Reading the data pointer of a buffer in the current call frame does not dereference it.
    let source = unsafe { buffer.data() };
    if source.is_null() {
        return Err(FfiError::invalid_argument(format!(
            "encountered a null scalar buffer in `{ASSERT_CUSTOM_CALL_TARGET}`",
        )));
    }

    match memory {
        // SAFETY: A rank-0 predicate buffer holds one byte, which XLA keeps readable while the handler runs.
        AssertionBufferMemory::Host => Ok(unsafe { source.cast::<u8>().read() } != 0),
        AssertionBufferMemory::Device(..) => match buffer_bytes(&[(source, 1)], memory)?.as_slice() {
            [bytes] if bytes.len() == 1 => Ok(bytes[0] != 0),
            _ => {
                Err(FfiError::internal(format!("read a predicate of the wrong size in `{ASSERT_CUSTOM_CALL_TARGET}`")))
            }
        },
    }
}

/// Reads and renders scalar observations together without narrowing integers or changing float precision.
fn scalar_observations(buffers: &[FfiBuffer<'_>], memory: AssertionBufferMemory) -> Result<Vec<String>, FfiError> {
    let sources = buffers
        .iter()
        .map(|buffer| {
            if buffer.rank() != 0 {
                return Err(FfiError::invalid_argument("assertion observations must be rank-0 buffers"));
            }

            // SAFETY: Reading the data pointer of a buffer in the current call frame does not dereference it.
            Ok((unsafe { buffer.data() }, observation_byte_count(buffer.element_type())?))
        })
        .collect::<Result<Vec<_>, _>>()?;

    buffers
        .iter()
        .zip(buffer_bytes(&sources, memory)?)
        .map(|(buffer, bytes)| format_observation(buffer.element_type(), &bytes))
        .collect()
}

/// Reads rank-0 signed 64-bit extent buffers together.
fn scalar_extents(buffers: &[FfiBuffer<'_>], memory: AssertionBufferMemory) -> Result<Vec<i64>, FfiError> {
    let sources = buffers
        .iter()
        .map(|buffer| {
            if buffer.element_type() != FfiBufferType::I64 || buffer.rank() != 0 {
                return Err(FfiError::invalid_argument(format!(
                    "expected the `{ASSERT_CUSTOM_CALL_TARGET}` observed extent to be a rank-0 `i64` buffer",
                )));
            }

            // SAFETY: Reading the data pointer of a buffer in the current call frame does not dereference it.
            Ok((unsafe { buffer.data() }, size_of::<i64>()))
        })
        .collect::<Result<Vec<_>, _>>()?;

    buffer_bytes(&sources, memory)?
        .into_iter()
        .map(|bytes| {
            Ok(i64::from_ne_bytes(bytes.try_into().map_err(|_| {
                FfiError::internal(format!("read an extent of the wrong size in `{ASSERT_CUSTOM_CALL_TARGET}`"))
            })?))
        })
        .collect()
}

/// Reads rank-0 `i64` and `u64` index buffers together and returns their exact values, including unsigned values
/// beyond the `i64` range, using a single stream synchronization for device memory.
fn scalar_indices(buffers: &[&FfiBuffer<'_>], memory: AssertionBufferMemory) -> Result<Vec<i128>, FfiError> {
    let sources = buffers
        .iter()
        .map(|buffer| match (buffer.element_type(), buffer.rank()) {
            // SAFETY: Reading the data pointer of a buffer in the current call frame does not dereference it.
            (FfiBufferType::I64 | FfiBufferType::U64, 0) => Ok((unsafe { buffer.data() }, size_of::<i64>())),
            (r#type, rank) => Err(FfiError::invalid_argument(format!(
                "expected the `{ASSERT_CUSTOM_CALL_TARGET}` index to be a rank-0 `i64` or `u64` buffer, but got a \
                 rank-{rank} `{type}` buffer",
            ))),
        })
        .collect::<Result<Vec<_>, _>>()?;

    buffers
        .iter()
        .zip(buffer_bytes(&sources, memory)?)
        .map(|(buffer, bytes)| {
            let bytes = <[u8; 8]>::try_from(bytes).map_err(|_| {
                FfiError::internal(format!("read an index of the wrong size in `{ASSERT_CUSTOM_CALL_TARGET}`"))
            })?;

            Ok(match buffer.element_type() {
                FfiBufferType::U64 => i128::from(u64::from_ne_bytes(bytes)),
                _ => i128::from(i64::from_ne_bytes(bytes)),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;
    use ryft_core::{
        AddOperation, AndOperation, Array as CoreArray, ArrayIrBatch, ArrayIrValue, ArrayOperation,
        ArrayReferenceDischarge, Assert, BatchAxis, BatchableOperation, BatchingContext, CompareOperation, Context,
        ConvertElementType, ConvertElementTypeOperation, DimensionBounds, DimensionDivOperation, DimensionError,
        DimensionFromScalarOperation, DimensionMaxOperation, DimensionOperation, DimensionPow, DimensionRemOperation,
        DimensionToScalarOperation, DimensionValue, Div, DynamicBroadcastOperation, DynamicPad, DynamicReshape,
        DynamicSliceBounds, DynamicSliceWithDimensions, EmptyRegionDriver, IotaOperation, Mul,
        Operation as CoreOperation, PartialValue, Placeholder, PrintOperation, ProgramBuilder, ProgramError,
        ReferenceReadOperation, ReferenceType, Rem, Reshape, Shape, StagingContext, Sub, TracingContext, TypeError,
        Typed, TypedProgram, batch,
    };
    use ryft_mlir::dialects::func;
    use ryft_mlir::{DetachedBlock, Location, Region};
    use ryft_pjrt::extensions::ffi::XLA_FFI_Buffer;
    use ryft_pjrt::{ExecutionDeviceInputs, Program};

    #[cfg(feature = "rocm-10")]
    use crate::Platform;
    use crate::lowering::tests::{MixedValue, dynamic_dimension, execute_mixed_program};
    use crate::operations::debugging::ensure_print_handler_is_registered;
    use crate::sessions::tests::{boolean_vector, domain_mesh, f32_vector, read_first_shard, replicated_scalar_type};
    use crate::tests::{
        cpu_client, execution_client, replicated_array, session_with_print_capture, test_compilation_options,
    };
    use crate::{
        Array, Constant, Operation, Options, ProgramLoweringExtension, ProgramLoweringOptions, RuntimeError, Session,
        stage,
    };

    use super::*;

    /// Registers the assertion handler and runs `module` on one CPU device.
    fn execute_assertion_module(module: &str) -> Result<(), Error> {
        let client = cpu_client(1);
        ensure_assertion_handler_is_registered(client)?;
        execute_assertion_module_on(client, module)
    }

    /// Compiles the StableHLO `module`, whose `@main` function takes no arguments, after replacing each `__TARGET__`
    /// with [`ASSERT_CUSTOM_CALL_TARGET`], and executes it once on `client` with an already registered handler.
    fn execute_assertion_module_on(client: &'static Client<'static>, module: &str) -> Result<(), Error> {
        let program = Program::Mlir { bytecode: module.replace("__TARGET__", ASSERT_CUSTOM_CALL_TARGET).into_bytes() };
        let executable = client.compile(&program, &test_compilation_options(client, None))?;
        let inputs = ExecutionDeviceInputs { inputs: &[], ..Default::default() };
        executable.execute(vec![inputs], Vec::new(), 0, None, None, None, None, &[])?.block_until_ready()?;
        Ok(())
    }

    /// Runs a shape assertion on scalar observations and returns its invalid-argument diagnostic if it fails.
    fn execute_shape_assertion(assertion: Assertion<'_>, observations: &[i128]) -> Result<(), String> {
        let mlir_context = MlirContext::new();
        let configuration = assertion.configuration(&mlir_context).unwrap();
        let mut constants = String::new();
        let mut arguments = vec!["%predicate".to_string()];
        let mut types = vec!["tensor<i1>"];
        for (index, value) in observations.iter().enumerate() {
            let r#type = if *value > i128::from(i64::MAX) { "tensor<ui64>" } else { "tensor<i64>" };
            constants.push_str(&format!("    %value{index} = stablehlo.constant dense<{value}> : {type}\n"));
            arguments.push(format!("%value{index}"));
            types.push(r#type);
        }
        arguments.push("%token".to_string());
        types.push("!stablehlo.token");
        let arguments = arguments.join(", ");
        let types = types.join(", ");
        let module = format!(
            indoc! {r#"
              module {{
                func.func @main() {{
                  %predicate = stablehlo.constant dense<false> : tensor<i1>
              {constants}    %token = stablehlo.create_token : !stablehlo.token
                  %0 = stablehlo.custom_call @"__TARGET__"({arguments})
                    {{api_version = 4 : i32, backend_config = {configuration}, has_side_effect = true}}
                    : ({types}) -> !stablehlo.token
                  return
                }}
              }}
            "#},
            constants = constants,
            arguments = arguments,
            configuration = configuration,
            types = types,
        );
        match execute_assertion_module(&module) {
            Ok(()) => Ok(()),
            Err(Error::Pjrt(PjrtError::InvalidArgument { message, .. })) => Err(message),
            Err(error) => panic!("unexpected error while executing `{configuration}` with {observations:?}: {error}"),
        }
    }

    /// Returns an XLA FFI buffer descriptor of `r#type` and `dimensions` over `bytes`. The descriptor points into
    /// `bytes` and `dimensions`, so callers keep both alive while any view of it is in use.
    fn ffi_buffer(r#type: FfiBufferType, bytes: &[u8], dimensions: &[i64]) -> XLA_FFI_Buffer {
        XLA_FFI_Buffer {
            struct_size: size_of::<XLA_FFI_Buffer>(),
            extension_start: std::ptr::null_mut(),
            // SAFETY: Converting a buffer type to its C enumeration value reads no memory.
            data_type: unsafe { r#type.to_c_api() },
            data: bytes.as_ptr().cast_mut().cast(),
            rank: dimensions.len() as i64,
            dimensions: dimensions.as_ptr(),
        }
    }

    /// Returns an [`FfiBuffer`] view of `descriptor`, whose lifetime is bounded by the borrow of `descriptor`.
    fn ffi_buffer_view(descriptor: &XLA_FFI_Buffer) -> Result<FfiBuffer<'_>, FfiError> {
        // SAFETY: `descriptor` is a valid, non-null descriptor that outlives the returned view, and the callers of
        // `ffi_buffer` keep the element bytes and dimensions that it points to alive while they use the view.
        unsafe { FfiBuffer::from_c_api(descriptor) }
    }

    /// Returns the message of an eager `ryft-core` failure that reports an invalid argument or an invalid type, which
    /// are the errors that the eager shape checks mirrored by the assertion validators return.
    fn eager_message(error: ProgramError) -> String {
        match error {
            ProgramError::InvalidArgument { message } | ProgramError::Type(TypeError::Invalid { message }) => message,
            error => panic!("unexpected eager error: {error:?}"),
        }
    }

    /// Appends a `return` of no values to `block`, whose arguments have `argument_types`, and renders the block as the
    /// body of the `@main` function of a module, which prints its operations together with their operands.
    fn render_main_function<'c, 't>(
        mlir_context: &'c MlirContext<'t>,
        block: DetachedBlock<'c, 't>,
        argument_types: &[TensorTypeRef<'c, 't>],
        location: LocationRef<'c, 't>,
    ) -> Result<String, Error> {
        block.as_ref().append_operation(func::r#return::<ValueRef, _>(&[], location)?)?;
        let mut region = mlir_context.region();
        region.append_block(block)?;
        let attributes = func::FuncAttributes {
            arguments: argument_types.iter().map(|r#type| (*r#type).into()).collect(),
            ..Default::default()
        };
        let module = mlir_context.module(location)?;
        module.body()?.append_operation(func::func("main", attributes, region, location)?)?;
        Ok(module.to_string())
    }

    #[test]
    fn test_assert_operation_lower() -> Result<(), Error> {
        // A bounded element assertion pins row-major layouts, passes the logical extents of its condition, and reports
        // the same failures as the reference backend.
        let predicate_type = ArrayType::new_static(DataType::Boolean, [3]);
        let observation_type = ArrayType::new_static(DataType::F32, [3]);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let predicate = builder.add_input(predicate_type.clone().into());
        let observation = builder.add_input(observation_type.clone().into());
        builder.add_instruction(
            AssertOperation::<ArrayType>::new("values must be valid")
                .with_labels(vec!["value".to_owned()])
                .with_failure_limit(NonZeroUsize::MIN),
            Vec::new(),
            vec![predicate, observation],
            None,
        )?;
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(vec![], vec![Placeholder; 2], vec![])?;
        assert_eq!(
            program.to_rendered_mlir(
                "main",
                &ProgramLoweringOptions::new()
                    .with_input_types(&[predicate_type.clone(), observation_type.clone()])
                    .with_output_types(&Vec::<ArrayType>::new()),
            )?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<3xi1>, %arg1: tensor<3xf32>) {
                    %0 = stablehlo.get_dimension_size %arg0, dim = 0 : (tensor<3xi1>) -> tensor<i32>
                    %1 = stablehlo.convert %0 : (tensor<i32>) -> tensor<i64>
                    %2 = stablehlo.after_all  : !stablehlo.token
                    %3 = stablehlo.custom_call @ryft.assert(%arg0, %arg1, %1, %2) {api_version = 4 : i32, \
                        backend_config = {failure_limit = 1 : i64, kind = \"elements\", label_0 = \"value\", \
                        label_count = 1 : i64, message = \"values must be valid\", predicate_rank = 1 : i64}, \
                        has_side_effect = true, operand_layouts = [dense<0> : tensor<1xindex>, dense<0> : \
                        tensor<1xindex>, dense<> : tensor<0xindex>, dense<> : tensor<0xindex>], result_layouts = \
                        [dense<> : tensor<0xindex>]} : (tensor<3xi1>, tensor<3xf32>, tensor<i64>, !stablehlo.token) -> \
                        !stablehlo.token
                    return
                  }
                }
            "},
        );

        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build()?.with_device_mesh(mesh.clone());
        let lowered = session.lower_program(&program, 0, &Options::new(mesh.clone()))?;
        let compiled = session.compile_program(&lowered)?;
        let predicates = boolean_vector(&session, &mesh, &[true, false, false]);
        let observations = f32_vector(&session, &mesh, &[1.0, -0.0, f32::NAN]);
        let error = session.execute_program(&compiled, vec![predicates, observations]).unwrap_err();
        let expected = CoreArray::vector(vec![true, false, false])?
            .assert_with_limit(
                "values must be valid",
                &[("value", CoreArray::vector(vec![1.0f32, -0.0, f32::NAN])?)],
                NonZeroUsize::MIN,
            )
            .unwrap_err();
        assert_eq!(error.to_string(), expected.to_string());
        Ok(())
    }

    #[test]
    fn test_assert_operation_lower_reports_bounded_element_failures() -> Result<(), Error> {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build()?.with_device_mesh(mesh.clone());
        // The condition is checked as a vector, as the batch items of a mapped scalar assertion, and as a matrix. The
        // staged closure cannot return errors, so a failed staging step panics the test.
        let limit = NonZeroUsize::MIN.saturating_add(1);
        for mode in [0, 1, 2] {
            let predicates = boolean_vector(&session, &mesh, &[true, false, false, false]);
            let observations = f32_vector(&session, &mesh, &[10., 20., 30., 40.]);
            let staged = stage::<_, Vec<ArrayType>, Vec<ArrayType>>(
                |inputs| {
                    if mode == 1 {
                        batch(
                            |(predicate, observation)| {
                                predicate.assert_with_limit("bounded check", &[("value", observation)], limit)
                            },
                            (inputs[0].clone(), inputs[1].clone()),
                            (BatchAxis::new(0), BatchAxis::new(0)),
                            (),
                            None,
                        )
                        .unwrap();
                    } else {
                        let predicate = if mode == 2 { inputs[0].reshape([2, 2]).unwrap() } else { inputs[0].clone() };
                        let observation =
                            if mode == 2 { inputs[1].reshape([2, 2]).unwrap() } else { inputs[1].clone() };
                        predicate.assert_with_limit("bounded check", &[("value", observation)], limit).unwrap();
                    }
                    vec![]
                },
                vec![predicates.r#type().into_owned(), observations.r#type().into_owned()],
                Options::new(mesh.clone()),
            )?
            .into_inner();
            let lowered = session.lower_program(staged.source_program().program(), 0, &Options::new(mesh.clone()))?;
            let compiled = session.compile_program(&lowered)?;
            let error = session.execute_program(&compiled, vec![predicates, observations.clone()]).unwrap_err();
            let expected = AssertionError::FailedElements {
                message: "bounded check".to_owned(),
                failures: vec![
                    AssertionFailure {
                        index: if mode == 2 { vec![0, 1] } else { vec![1] },
                        observations: vec![("value".to_owned(), "20".to_owned())],
                    },
                    AssertionFailure {
                        index: if mode == 2 { vec![1, 0] } else { vec![2] },
                        observations: vec![("value".to_owned(), "30".to_owned())],
                    },
                ],
                omitted: 1,
            };
            assert_eq!(error.to_string(), expected.to_string());
            let predicates = boolean_vector(&session, &mesh, &[true; 4]);
            assert!(session.execute_program(&compiled, vec![predicates, observations])?.is_empty());
        }
        Ok(())
    }

    #[test]
    fn test_assert_operation_lower_reports_bounded_sub_byte_observations() -> Result<(), Error> {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build()?.with_device_mesh(mesh.clone());
        for (data_type, values) in [
            (DataType::I1, [0., -1., 0., -1.]),
            (DataType::U1, [0., 1., 0., 1.]),
            (DataType::I2, [0., -2., -1., 1.]),
            (DataType::U2, [0., 1., 2., 3.]),
            (DataType::I4, [0., -8., -1., 7.]),
            (DataType::U4, [0., 1., 8., 15.]),
        ] {
            let predicates = boolean_vector(&session, &mesh, &[false; 4]);
            let observations = f32_vector(&session, &mesh, &values);
            let staged = stage::<_, Vec<ArrayType>, Vec<ArrayType>>(
                |inputs| {
                    // The staged closure cannot return errors, so a failed staging step panics the test.
                    let observation = inputs[1].convert_element_type(data_type).unwrap();
                    inputs[0]
                        .assert_with_limit(
                            "narrow values",
                            &[("value", observation)],
                            NonZeroUsize::MIN.saturating_add(2),
                        )
                        .unwrap();
                    vec![]
                },
                vec![predicates.r#type().into_owned(), observations.r#type().into_owned()],
                Options::new(mesh.clone()),
            )?
            .into_inner();
            let lowered = session.lower_program(staged.source_program().program(), 0, &Options::new(mesh.clone()))?;
            let compiled = session.compile_program(&lowered)?;
            let error = session.execute_program(&compiled, vec![predicates, observations]).unwrap_err();
            let expected = AssertionError::FailedElements {
                message: "narrow values".to_owned(),
                failures: values
                    .iter()
                    .take(3)
                    .enumerate()
                    .map(|(index, value)| AssertionFailure {
                        index: vec![index],
                        observations: vec![("value".to_owned(), value.to_string())],
                    })
                    .collect(),
                omitted: 1,
            };
            assert_eq!(error.to_string(), expected.to_string(), "{data_type}");
        }
        Ok(())
    }

    #[test]
    fn test_assert_operation_lower_reports_scalar_observations() -> Result<(), Error> {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build()?.with_device_mesh(mesh.clone());
        let predicate_type = replicated_scalar_type(&mesh, DataType::Boolean);
        for observations in [
            vec![],
            vec![
                ("unsigned", DataType::U64, u64::MAX.to_ne_bytes().to_vec(), u64::MAX.to_string()),
                ("signed", DataType::I64, i64::MIN.to_ne_bytes().to_vec(), i64::MIN.to_string()),
                ("float", DataType::F32, (-0.5f32).to_ne_bytes().to_vec(), "-0.5".to_owned()),
                ("boolean", DataType::Boolean, vec![1], "true".to_owned()),
            ],
        ] {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let predicate = builder.add_input(predicate_type.clone().into());
            let predicate = builder.add_instruction(AndOperation::new(), vec![], vec![predicate, predicate], None)?[0];
            let mut inputs = vec![predicate];
            for (_, data_type, _, _) in &observations {
                inputs.push(builder.add_input(replicated_scalar_type(&mesh, *data_type).into()));
            }
            builder.add_instruction(
                AssertOperation::<Type>::new("scalar check")
                    .with_labels(observations.iter().map(|(label, _, _, _)| (*label).to_owned()).collect()),
                Vec::new(),
                inputs,
                None,
            )?;
            let program = builder.build::<Vec<Constant>, Vec<Constant>>(
                vec![],
                vec![Placeholder; observations.len() + 1],
                vec![],
            )?;
            let lowered = session.lower_program(&program, 0, &Options::new(mesh.clone()))?;
            let compiled = session.compile_program(&lowered)?;
            for passed in [true, false] {
                let mut inputs = vec![Array::from_host_buffer(
                    &session,
                    predicate_type.clone(),
                    mesh.clone(),
                    None,
                    [u8::from(passed)],
                )?];
                for (_, data_type, bytes, _) in &observations {
                    inputs.push(Array::from_host_buffer(
                        &session,
                        replicated_scalar_type(&mesh, *data_type),
                        mesh.clone(),
                        None,
                        bytes,
                    )?);
                }
                let output = session.execute_program(&compiled, inputs);
                if passed {
                    assert!(output?.is_empty());
                } else {
                    let expected = AssertionError::Failed {
                        message: "scalar check".to_owned(),
                        observations: observations
                            .iter()
                            .map(|(label, _, _, rendered)| ((*label).to_owned(), rendered.clone()))
                            .collect(),
                    };
                    let error = output.unwrap_err();
                    assert_eq!(error.to_string(), expected.to_string());
                }
            }
        }

        // A mapped scalar assertion reports its first failing batch item together with its index.
        let predicates = boolean_vector(&session, &mesh, &[true, false, false]);
        let observations = f32_vector(&session, &mesh, &[10., 20., 30.]);
        let staged = stage::<_, Vec<ArrayType>, Vec<ArrayType>>(
            |inputs| {
                // The staged closure cannot return errors, so a failed staging step panics the test.
                batch(
                    |(predicate, observation)| predicate.assert("mapped check", &[("value", observation)]),
                    (inputs[0].clone(), inputs[1].clone()),
                    (BatchAxis::new(0), BatchAxis::new(0)),
                    (),
                    None,
                )
                .unwrap();
                vec![]
            },
            vec![predicates.r#type().into_owned(), observations.r#type().into_owned()],
            Options::new(mesh.clone()),
        )?
        .into_inner();
        let program = staged.source_program().program();
        let lowered = session.lower_program(program, 0, &Options::new(mesh.clone()))?;
        let compiled = session.compile_program(&lowered)?;
        let error = session.execute_program(&compiled, vec![predicates, observations]).unwrap_err();
        let expected = AssertionError::Failed {
            message: "mapped check".to_owned(),
            observations: vec![("value".to_owned(), "20".to_owned()), ("batch_index".to_owned(), "1".to_owned())],
        };
        assert_eq!(error.to_string(), expected.to_string());
        Ok(())
    }

    #[test]
    fn test_assert_operation_lower_reports_narrow_scalar_observations() -> Result<(), Error> {
        // One-bit and other sub-byte integer observations render as the reference backend renders them, even though
        // Boolean, `i1`, and `u1` values share one carrier.
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build()?.with_device_mesh(mesh.clone());
        for (data_type, value) in [
            (DataType::I1, -1f32),
            (DataType::U1, 1.),
            (DataType::I2, -2.),
            (DataType::U2, 3.),
            (DataType::I4, -8.),
            (DataType::U4, 15.),
        ] {
            let predicate = replicated_array(&session, &mesh, DataType::Boolean, &[], &[0]);
            let observation = replicated_array(&session, &mesh, DataType::F32, &[], &value.to_ne_bytes());
            let staged = stage::<_, Vec<ArrayType>, Vec<ArrayType>>(
                |inputs| {
                    // The staged closure cannot return errors, so a failed staging step panics the test.
                    let observation = inputs[1].convert_element_type(data_type).unwrap();
                    inputs[0].assert("narrow value", &[("value", observation)]).unwrap();
                    vec![]
                },
                vec![predicate.r#type().into_owned(), observation.r#type().into_owned()],
                Options::new(mesh.clone()),
            )?
            .into_inner();
            let lowered = session.lower_program(staged.source_program().program(), 0, &Options::new(mesh.clone()))?;
            let compiled = session.compile_program(&lowered)?;
            let error = session.execute_program(&compiled, vec![predicate, observation]).unwrap_err();
            let expected = CoreArray::scalar(false)?
                .assert("narrow value", &[("value", CoreArray::scalar(value)?.convert_element_type(data_type)?)])
                .unwrap_err();
            assert_eq!(error.to_string(), expected.to_string(), "{data_type}");
        }
        Ok(())
    }

    #[test]
    fn test_assert_operation_lower_dimensions() -> Result<(), Error> {
        // A condition over first-class dimensions crosses the custom call boundary as an `i1` scalar computed from
        // their `i64` carriers, after the bounds assertions of the dimensions themselves.
        let scalar_type = ArrayType::scalar(DataType::I64);
        let left_variable = DimensionVariable::new("left", DimensionBounds::new(1, Some(9))?);
        let right_variable = DimensionVariable::new("right", DimensionBounds::new(1, Some(9))?);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let left = builder.add_input(scalar_type.clone().into());
        let right = builder.add_input(scalar_type.clone().into());
        let left_dimension = builder.add_instruction(
            DimensionFromScalarOperation::new(left_variable.into()),
            Vec::new(),
            vec![left],
            None,
        )?[0];
        let right_dimension = builder.add_instruction(
            DimensionFromScalarOperation::new(right_variable.into()),
            Vec::new(),
            vec![right],
            None,
        )?[0];
        let predicate = builder.add_instruction(
            CompareOperation::<Type>::new(ComparisonDirection::Equal),
            Vec::new(),
            vec![left_dimension, right_dimension],
            None,
        )?[0];
        builder.add_instruction(
            AssertOperation::<Type>::new("dimensions must agree"),
            Vec::new(),
            vec![predicate],
            None,
        )?;
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(vec![], vec![Placeholder, Placeholder], vec![])?;
        let lowered = program.to_mlir(
            "main",
            &ProgramLoweringOptions::new()
                .without_pruning()
                .with_input_types(&vec![scalar_type.clone(), scalar_type])
                .with_output_types(&Vec::<ArrayType>::new())
                .without_boundary_shardings()
                .with_target_platform(Some("cpu"))
                .with_reference_bindings(Vec::new(), Vec::new(), Vec::new()),
        )?;
        let (stable_hlo, boundary_mapping, runtime_requirements) = lowered.into_parts();
        assert_eq!(runtime_requirements.as_ref(), &[RuntimeRequirement::builtin(ASSERT_CUSTOM_CALL_TARGET)]);
        assert!(boundary_mapping.requires_assertion_handler());
        assert!(boundary_mapping.has_effects());
        assert!(!boundary_mapping.has_ordered_io());
        assert!(!boundary_mapping.has_unordered_io());
        assert_eq!(boundary_mapping.ordered_io_input_index(), None);
        assert_eq!(boundary_mapping.ordered_io_output_index(), None);
        assert_eq!(boundary_mapping.executable_input_count(), 2);
        assert_eq!(
            stable_hlo,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<i64>, %arg1: tensor<i64>) {
                    %0 = stablehlo.convert %arg0 : tensor<i64>
                    %c = stablehlo.constant dense<1> : tensor<i64>
                    %1 = stablehlo.compare GE, %0, %c, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %c_0 = stablehlo.constant dense<9> : tensor<i64>
                    %2 = stablehlo.compare LT, %0, %c_0, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %3 = stablehlo.and %1, %2 : tensor<i1>
                    %4 = stablehlo.after_all  : !stablehlo.token
                    %5 = stablehlo.custom_call @ryft.assert(%3, %0, %4) {api_version = 4 : i32, backend_config = \
                        {bounds = \"[1, 9)\", dimension = \"left\", kind = \"dimension_from_scalar\"}, has_side_effect = true} : \
                        (tensor<i1>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                    %6 = stablehlo.convert %arg1 : tensor<i64>
                    %c_1 = stablehlo.constant dense<1> : tensor<i64>
                    %7 = stablehlo.compare GE, %6, %c_1, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %c_2 = stablehlo.constant dense<9> : tensor<i64>
                    %8 = stablehlo.compare LT, %6, %c_2, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %9 = stablehlo.and %7, %8 : tensor<i1>
                    %10 = stablehlo.custom_call @ryft.assert(%9, %6, %5) {api_version = 4 : i32, backend_config = \
                        {bounds = \"[1, 9)\", dimension = \"right\", kind = \"dimension_from_scalar\"}, has_side_effect = true} : \
                        (tensor<i1>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                    %11 = stablehlo.compare EQ, %0, %6, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %12 = stablehlo.custom_call @ryft.assert(%11, %10) {api_version = 4 : i32, backend_config = {kind \
                        = \"generic\", label_count = 0 : i64, message = \"dimensions must agree\"}, has_side_effect = \
                        true} : (tensor<i1>, !stablehlo.token) -> !stablehlo.token
                    return
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_assert_operation_lower_separates_assertion_and_io_token_chains() -> Result<(), Error> {
        let scalar_type = ArrayType::scalar(DataType::I64);
        let left_variable = DimensionVariable::new("left", DimensionBounds::new(1, Some(9))?);
        let right_variable = DimensionVariable::new("right", DimensionBounds::new(1, Some(9))?);

        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let left = builder.add_input(scalar_type.clone().into());
        let right = builder.add_input(scalar_type.clone().into());
        let left_dimension = builder.add_instruction(
            DimensionFromScalarOperation::new(left_variable.into()),
            Vec::new(),
            vec![left],
            None,
        )?[0];
        let right_dimension = builder.add_instruction(
            DimensionFromScalarOperation::new(right_variable.into()),
            Vec::new(),
            vec![right],
            None,
        )?[0];
        let predicate = builder.add_instruction(
            CompareOperation::<Type>::new(ComparisonDirection::LessThanOrEqual),
            Vec::new(),
            vec![left_dimension, right_dimension],
            None,
        )?[0];
        builder.add_instruction(
            AssertOperation::<Type>::new("`left_dimension` <= `right_dimension`")
                .with_labels(vec!["left_dimension".to_owned(), "right_dimension".to_owned()]),
            Vec::new(),
            vec![predicate, left_dimension, right_dimension],
            None,
        )?;
        builder.add_instruction(PrintOperation::<ArrayType>::new("value"), Vec::new(), vec![left], None)?;
        let predicate = builder.add_instruction(
            CompareOperation::<Type>::new(ComparisonDirection::Equal),
            Vec::new(),
            vec![left_dimension, right_dimension],
            None,
        )?[0];
        builder.add_instruction(
            AssertOperation::<Type>::new("`left_dimension` == `right_dimension`")
                .with_labels(vec!["left_dimension".to_owned(), "right_dimension".to_owned()]),
            Vec::new(),
            vec![predicate, left_dimension, right_dimension],
            None,
        )?;
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(
            vec![left],
            vec![Placeholder, Placeholder],
            vec![Placeholder],
        )?;
        let module = program.to_rendered_mlir("main", &ProgramLoweringOptions::new())?;

        // The two gateway bounds checks and two explicit requirements share the assertion chain. The print receives
        // a separately created token, so it has no artificial dependency on either neighboring assertion.
        assert_eq!(
            module,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<i64>, %arg1: tensor<i64>) -> tensor<i64> {
                    %0 = stablehlo.convert %arg0 : tensor<i64>
                    %c = stablehlo.constant dense<1> : tensor<i64>
                    %1 = stablehlo.compare GE, %0, %c, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %c_0 = stablehlo.constant dense<9> : tensor<i64>
                    %2 = stablehlo.compare LT, %0, %c_0, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %3 = stablehlo.and %1, %2 : tensor<i1>
                    %4 = stablehlo.after_all  : !stablehlo.token
                    %5 = stablehlo.custom_call @ryft.assert(%3, %0, %4) {api_version = 4 : i32, backend_config = \
                        {bounds = \"[1, 9)\", dimension = \"left\", kind = \"dimension_from_scalar\"}, has_side_effect = true} : \
                        (tensor<i1>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                    %6 = stablehlo.convert %arg1 : tensor<i64>
                    %c_1 = stablehlo.constant dense<1> : tensor<i64>
                    %7 = stablehlo.compare GE, %6, %c_1, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %c_2 = stablehlo.constant dense<9> : tensor<i64>
                    %8 = stablehlo.compare LT, %6, %c_2, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %9 = stablehlo.and %7, %8 : tensor<i1>
                    %10 = stablehlo.custom_call @ryft.assert(%9, %6, %5) {api_version = 4 : i32, backend_config = \
                        {bounds = \"[1, 9)\", dimension = \"right\", kind = \"dimension_from_scalar\"}, has_side_effect = true} : \
                        (tensor<i1>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                    %11 = stablehlo.compare LE, %0, %6, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %12 = stablehlo.custom_call @ryft.assert(%11, %0, %6, %10) {api_version = 4 : i32, backend_config \
                        = {kind = \"generic\", label_0 = \"left_dimension\", label_1 = \"right_dimension\", \
                        label_count = 2 : i64, message = \"`left_dimension` <= `right_dimension`\"}, has_side_effect = \
                        true} : (tensor<i1>, tensor<i64>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                    %13 = stablehlo.after_all  : !stablehlo.token
                    %14 = stablehlo.custom_call @ryft.print(%arg0, %13) {api_version = 4 : i32, backend_config = \
                        {label = \"value\"}, has_side_effect = true, operand_layouts = [dense<> : tensor<0xindex>, \
                        dense<> : tensor<0xindex>], result_layouts = [dense<> : tensor<0xindex>]} : (tensor<i64>, \
                        !stablehlo.token) -> !stablehlo.token
                    %15 = stablehlo.compare EQ, %0, %6, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %16 = stablehlo.custom_call @ryft.assert(%15, %0, %6, %12) {api_version = 4 : i32, backend_config \
                        = {kind = \"generic\", label_0 = \"left_dimension\", label_1 = \"right_dimension\", \
                        label_count = 2 : i64, message = \"`left_dimension` == `right_dimension`\"}, has_side_effect = \
                        true} : (tensor<i1>, tensor<i64>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                    return %arg0 : tensor<i64>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_assert_operation_lower_does_not_merge_ordered_io_chains() -> Result<(), Error> {
        let client = cpu_client(1);
        ensure_print_handler_is_registered(client)?;
        let mesh = domain_mesh(client, "x", 1);
        let (session, prints) = session_with_print_capture(client)?;
        let session = session.with_device_mesh(mesh.clone());
        let input_type = replicated_scalar_type(&mesh, DataType::I64);
        let bounds = DimensionBounds::new(0, Some(10))?;
        let left_type = DimensionType::new("left", bounds);
        let right_type = DimensionType::new("right", bounds);

        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let left_input = builder.add_input(input_type.clone().into());
        let right_input = builder.add_input(input_type.clone().into());
        builder.add_instruction(PrintOperation::<ArrayType>::new("left"), Vec::new(), vec![left_input], None)?;
        let left = builder.add_instruction(
            DimensionFromScalarOperation::new(left_type.clone()),
            Vec::new(),
            vec![left_input],
            None,
        )?[0];
        let right = builder.add_instruction(
            DimensionFromScalarOperation::new(right_type.clone()),
            Vec::new(),
            vec![right_input],
            None,
        )?[0];
        let predicate = builder.add_instruction(
            CompareOperation::<Type>::new(ComparisonDirection::LessThanOrEqual),
            Vec::new(),
            vec![left, right],
            None,
        )?[0];
        builder.add_instruction(
            AssertOperation::<Type>::new("`left` <= `right`").with_labels(vec!["left".to_owned(), "right".to_owned()]),
            Vec::new(),
            vec![predicate, left, right],
            None,
        )?;
        let output =
            builder.add_instruction(PrintOperation::<ArrayType>::new("right"), Vec::new(), vec![right_input], None)?[0];
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(
            vec![output],
            vec![Placeholder, Placeholder],
            vec![Placeholder],
        )?;
        let lowered = session.lower_program(&program, 0, &Options::new(mesh.clone()))?;
        // Only assertions create a local chain. Ordered I/O is seeded from the hidden physical input.
        assert!(lowered.invocation().boundary_mapping().has_ordered_io());
        assert!(lowered.invocation().boundary_mapping().requires_assertion_handler());
        assert_eq!(lowered.stable_hlo().matches("stablehlo.after_all").count(), 1, "{}", lowered.stable_hlo());
        let compiled = session.compile_program(&lowered)?;
        let input = |value: i64| {
            Array::from_host_buffer(&session, input_type.clone(), mesh.clone(), None, value.to_ne_bytes().as_slice())
        };

        let output = session.execute_program(&compiled, vec![input(3)?, input(4)?]);
        session.synchronize()?;
        let lines = prints.take_lines();
        let output = output?;
        assert_eq!(lines.len(), 2);
        assert!(lines[0].starts_with("left: "), "{:?}", lines);
        assert!(lines[1].starts_with("right: "), "{:?}", lines);
        assert_eq!(read_first_shard::<i64>(client, &output[0]), vec![4]);
        Ok(())
    }

    #[test]
    fn test_assert_operation_lower_reports_the_first_failure() -> Result<(), Error> {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build()?.with_device_mesh(mesh.clone());
        let input_type = replicated_scalar_type(&mesh, DataType::I64);
        let bounds = DimensionBounds::new(0, Some(10))?;
        let first_type = DimensionType::new("first", bounds);
        let second_type = DimensionType::new("second", bounds);
        let third_type = DimensionType::new("third", bounds);

        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let first_input = builder.add_input(input_type.clone().into());
        let second_input = builder.add_input(input_type.clone().into());
        let third_input = builder.add_input(input_type.clone().into());
        let first = builder.add_instruction(
            DimensionFromScalarOperation::new(first_type.clone()),
            Vec::new(),
            vec![first_input],
            None,
        )?[0];
        let second = builder.add_instruction(
            DimensionFromScalarOperation::new(second_type.clone()),
            Vec::new(),
            vec![second_input],
            None,
        )?[0];
        let third = builder.add_instruction(
            DimensionFromScalarOperation::new(third_type.clone()),
            Vec::new(),
            vec![third_input],
            None,
        )?[0];
        let predicate = builder.add_instruction(
            CompareOperation::<Type>::new(ComparisonDirection::LessThanOrEqual),
            Vec::new(),
            vec![first, second],
            None,
        )?[0];
        builder.add_instruction(
            AssertOperation::<Type>::new("`first` <= `second`")
                .with_labels(vec!["first".to_owned(), "second".to_owned()]),
            Vec::new(),
            vec![predicate, first, second],
            None,
        )?;
        let predicate = builder.add_instruction(
            CompareOperation::<Type>::new(ComparisonDirection::LessThanOrEqual),
            Vec::new(),
            vec![second, third],
            None,
        )?[0];
        builder.add_instruction(
            AssertOperation::<Type>::new("`second` <= `third`")
                .with_labels(vec!["second".to_owned(), "third".to_owned()]),
            Vec::new(),
            vec![predicate, second, third],
            None,
        )?;
        let output = builder.add_instruction(DimensionToScalarOperation, Vec::new(), vec![third], None)?[0];
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(
            vec![output],
            vec![Placeholder, Placeholder, Placeholder],
            vec![Placeholder],
        )?;
        let lowered = session.lower_program(&program, 0, &Options::new(mesh.clone()))?;
        assert_eq!(lowered.stable_hlo().matches("@ryft.assert").count(), 5, "{}", lowered.stable_hlo());
        let compiled = session.compile_program(&lowered)?;
        let input = |value: i64| {
            Array::from_host_buffer(&session, input_type.clone(), mesh.clone(), None, value.to_ne_bytes().as_slice())
        };

        let error = session.execute_program(&compiled, vec![input(4)?, input(3)?, input(2)?]).unwrap_err();
        assert_eq!(error.to_string(), "assertion failed: `first` <= `second`; first=4, second=3");
        Ok(())
    }

    #[test]
    fn test_assert_operation_lower_preserves_diagnostics() -> Result<(), Error> {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build()?.with_device_mesh(mesh.clone());
        let input_type = replicated_scalar_type(&mesh, DataType::I64);
        let bounds = DimensionBounds::new(0, Some(20))?;
        let left_type = DimensionType::new("left", bounds);
        let right_type = DimensionType::new("right", bounds);
        for (left_value, right_value, divisible) in [(3i64, 4i64, false), (7, 3, true), (7, 0, true)] {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let left_input = builder.add_input(input_type.clone().into());
            let right_input = builder.add_input(input_type.clone().into());
            let left = builder.add_instruction(
                DimensionFromScalarOperation::new(left_type.clone()),
                Vec::new(),
                vec![left_input],
                None,
            )?[0];
            let right = builder.add_instruction(
                DimensionFromScalarOperation::new(right_type.clone()),
                Vec::new(),
                vec![right_input],
                None,
            )?[0];
            let mut output = right;
            let (predicate, message) = if divisible {
                let zero = builder.add_constant(Constant::Dimension(DimensionValue::constant(0)?));
                let one = builder.add_constant(Constant::Dimension(DimensionValue::constant(1)?));
                let positive = builder.add_instruction(
                    CompareOperation::<Type>::new(ComparisonDirection::GreaterThan),
                    Vec::new(),
                    vec![right, zero],
                    None,
                )?[0];
                builder.add_instruction(
                    AssertOperation::<Type>::new("divisor must be positive").with_labels(vec!["right".to_owned()]),
                    Vec::new(),
                    vec![positive, right],
                    None,
                )?;
                let one_type = DimensionValue::constant(1)?.r#type().into_owned();
                let maximum = DimensionMaxOperation::new(&right_type, &one_type)?;
                let safe_type = maximum.infer_output_types(&[right_type.clone(), one_type], &[])?.remove(0);
                let safe =
                    builder.add_instruction(DimensionOperation::Max(maximum), Vec::new(), vec![right, one], None)?[0];
                let remainder = builder.add_instruction(
                    DimensionOperation::Rem(DimensionRemOperation::new(&left_type, &safe_type)?),
                    Vec::new(),
                    vec![left, safe],
                    None,
                )?[0];
                output = builder.add_instruction(
                    DimensionOperation::Div(DimensionDivOperation::new(&left_type, &safe_type)?),
                    Vec::new(),
                    vec![left, safe],
                    None,
                )?[0];
                (
                    builder.add_instruction(
                        CompareOperation::<Type>::new(ComparisonDirection::Equal),
                        Vec::new(),
                        vec![remainder, zero],
                        None,
                    )?[0],
                    "`left` must be divisible by `right`",
                )
            } else {
                (
                    builder.add_instruction(
                        CompareOperation::<Type>::new(ComparisonDirection::Equal),
                        Vec::new(),
                        vec![left, right],
                        None,
                    )?[0],
                    "dimensions must agree",
                )
            };
            builder.add_instruction(
                AssertOperation::<Type>::new(message).with_labels(vec!["left".to_owned(), "right".to_owned()]),
                Vec::new(),
                vec![predicate, left, right],
                None,
            )?;
            let output = builder.add_instruction(DimensionToScalarOperation, Vec::new(), vec![output], None)?[0];
            let program = builder.build::<Vec<Constant>, Vec<Constant>>(
                vec![output],
                vec![Placeholder, Placeholder],
                vec![Placeholder],
            )?;
            let lowered = session.lower_program(&program, 0, &Options::new(mesh.clone()))?;
            let compiled = session.compile_program(&lowered)?;
            let input = |value: i64| {
                Array::from_host_buffer(
                    &session,
                    input_type.clone(),
                    mesh.clone(),
                    None,
                    value.to_ne_bytes().as_slice(),
                )
            };
            let error = session.execute_program(&compiled, vec![input(left_value)?, input(right_value)?]).unwrap_err();
            let expected = if right_value == 0 {
                AssertionError::Failed {
                    message: "divisor must be positive".to_owned(),
                    observations: vec![("right".to_owned(), "0".to_owned())],
                }
            } else {
                AssertionError::Failed {
                    message: message.to_owned(),
                    observations: vec![
                        ("left".to_owned(), left_value.to_string()),
                        ("right".to_owned(), right_value.to_string()),
                    ],
                }
            };
            assert_eq!(error.to_string(), expected.to_string());
        }
        Ok(())
    }

    #[test]
    fn test_assert_operation_lower_reports_dynamically_batched_failures() -> Result<(), Error> {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build()?.with_device_mesh(mesh.clone());
        let input_type = replicated_scalar_type(&mesh, DataType::I64);
        for bounded in [false, true] {
            let extent = DimensionVariable::new("batch", DimensionBounds::new(0, Some(5))?);
            let context = TracingContext::<Constant, Operation>::new();
            let size = context.input(input_type.clone().into());
            let limit = context.input(input_type.clone().into());
            let dimension = context
                .bind(DimensionFromScalarOperation::new(extent.clone().into()), Vec::new(), &[size])?
                .remove(0);
            let indices = context
                .bind(
                    IotaOperation::new(ArrayType::new(DataType::I64, Shape::new(vec![extent.into()])), 0)?,
                    Vec::new(),
                    std::slice::from_ref(&dimension),
                )?
                .remove(0);
            let limits = context
                .bind(DynamicBroadcastOperation::new(Vec::new()), Vec::new(), &[limit, dimension.clone()])?
                .remove(0);
            let predicates = context
                .bind(
                    Operation::Array(ArrayOperation::Compare(CompareOperation::new(ComparisonDirection::LessThan))),
                    Vec::new(),
                    &[indices.clone(), limits],
                )?
                .remove(0);
            let batching = BatchingContext::new(context.clone(), dimension);
            let operation = AssertOperation::new("dynamic mapped check").with_labels(vec!["value".to_owned()]);
            let operation =
                if bounded { operation.with_failure_limit(NonZeroUsize::MIN.saturating_add(1)) } else { operation };
            operation.batch(
                &batching,
                &EmptyRegionDriver,
                &[ArrayIrBatch::new(predicates, 0)?, ArrayIrBatch::new(indices, 0)?],
            )?;
            let program = context.builder().borrow().clone().build::<Vec<Constant>, Vec<Constant>>(
                vec![],
                vec![Placeholder; 2],
                vec![],
            )?;
            let lowered = session.lower_program(&program, 0, &Options::new(mesh.clone()))?;
            let compiled = session.compile_program(&lowered)?;
            for (size, limit) in [(0i64, 0i64), (1, 1), (3, 3)] {
                let inputs = [size, limit]
                    .into_iter()
                    .map(|value| {
                        Array::from_host_buffer(&session, input_type.clone(), mesh.clone(), None, value.to_ne_bytes())
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                assert!(session.execute_program(&compiled, inputs)?.is_empty());
            }
            let inputs = [3i64, 1i64]
                .into_iter()
                .map(|value| {
                    Array::from_host_buffer(&session, input_type.clone(), mesh.clone(), None, value.to_ne_bytes())
                })
                .collect::<Result<Vec<_>, _>>()?;
            let error = session.execute_program(&compiled, inputs).unwrap_err();
            let expected = if bounded {
                AssertionError::FailedElements {
                    message: "dynamic mapped check".to_owned(),
                    failures: vec![
                        AssertionFailure { index: vec![1], observations: vec![("value".to_owned(), "1".to_owned())] },
                        AssertionFailure { index: vec![2], observations: vec![("value".to_owned(), "2".to_owned())] },
                    ],
                    omitted: 0,
                }
            } else {
                AssertionError::Failed {
                    message: "dynamic mapped check".to_owned(),
                    observations: vec![
                        ("value".to_owned(), "1".to_owned()),
                        ("batch_index".to_owned(), "1".to_owned()),
                    ],
                }
            };
            assert_eq!(error.to_string(), expected.to_string());
        }
        Ok(())
    }

    #[test]
    fn test_assert_operation_lower_reports_dynamically_batched_replicated_failures() -> Result<(), Error> {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build()?.with_device_mesh(mesh.clone());
        let input_type = replicated_scalar_type(&mesh, DataType::I64);
        for bounded in [false, true] {
            let context = TracingContext::<Constant, Operation>::new();
            let size = context.input(input_type.clone().into());
            let dimension = context
                .bind(
                    DimensionFromScalarOperation::new(
                        DimensionVariable::new("batch", DimensionBounds::new(0, Some(5))?).into(),
                    ),
                    Vec::new(),
                    std::slice::from_ref(&size),
                )?
                .remove(0);
            let condition = context.lift(Constant::Boolean(false))?;
            let batching = BatchingContext::new(context.clone(), dimension);
            let operation = AssertOperation::new("dynamic replicated check").with_labels(vec!["size".to_owned()]);
            let operation =
                if bounded { operation.with_failure_limit(NonZeroUsize::MIN.saturating_add(1)) } else { operation };
            operation.batch(
                &batching,
                &EmptyRegionDriver,
                &[ArrayIrBatch::replicated(condition), ArrayIrBatch::replicated(size)],
            )?;
            let program = context.builder().borrow().clone().build::<Vec<Constant>, Vec<Constant>>(
                vec![],
                vec![Placeholder],
                vec![],
            )?;
            let lowered = session.lower_program(&program, 0, &Options::new(mesh.clone()))?;
            let compiled = session.compile_program(&lowered)?;
            let empty = Array::from_host_buffer(&session, input_type.clone(), mesh.clone(), None, 0i64.to_ne_bytes())?;
            assert!(session.execute_program(&compiled, vec![empty])?.is_empty());
            let nonempty =
                Array::from_host_buffer(&session, input_type.clone(), mesh.clone(), None, 3i64.to_ne_bytes())?;
            let error = session.execute_program(&compiled, vec![nonempty]).unwrap_err();
            let expected = if bounded {
                AssertionError::FailedElements {
                    message: "dynamic replicated check".to_owned(),
                    failures: vec![
                        AssertionFailure { index: vec![0], observations: vec![("size".to_owned(), "3".to_owned())] },
                        AssertionFailure { index: vec![1], observations: vec![("size".to_owned(), "3".to_owned())] },
                    ],
                    omitted: 1,
                }
            } else {
                AssertionError::Failed {
                    message: "dynamic replicated check".to_owned(),
                    observations: vec![("size".to_owned(), "3".to_owned())],
                }
            };
            assert_eq!(error.to_string(), expected.to_string());
        }
        Ok(())
    }

    #[test]
    fn test_guard_operation_lower() -> Result<(), Error> {
        // `[f64[m], f64[2], f64[k]]` entering `[f64[n], f64[n], f64[n]]` with a retained `m` checks `m = k = 2` and
        // returns all three values at `f64[m]`. The exact value is padded to the bound of `m`, and the value of `k`,
        // whose bound is larger, is sliced to the checked extent before it is padded, so their sum is well typed.
        let wide = DimensionBounds::positive(Some(9))?;
        let n = DimensionType::new("n", wide);
        let m = DimensionType::new("m", DimensionBounds::positive(Some(5))?);
        let k = DimensionType::new("k", wide);
        let vector = |dimension: &DimensionType| -> Type {
            ArrayType::new(DataType::F64, Shape::new(vec![dimension.simplified_dimension()])).into()
        };
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let first = builder.add_input(vector(&m));
        let second = builder.add_input(ArrayType::new_static(DataType::F64, [2]).into());
        let third = builder.add_input(vector(&k));
        let guard = GuardOperation::new("region", vec![vector(&n), vector(&n), vector(&n)])
            .with_retained_identities(vec![m.to_variable()]);
        let outputs = builder.add_instruction(guard, Vec::new(), vec![first, second, third], None)?.to_vec();
        assert_eq!(builder.atoms()[outputs[1].index()].r#type().as_ref(), &vector(&m));
        assert_eq!(builder.atoms()[outputs[2].index()].r#type().as_ref(), &vector(&m));
        let partial = builder.add_instruction(
            AddOperation::<ArrayType>::new(),
            Vec::new(),
            vec![outputs[0], outputs[1]],
            None,
        )?[0];
        let sum =
            builder.add_instruction(AddOperation::<ArrayType>::new(), Vec::new(), vec![partial, outputs[2]], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![sum], vec![Placeholder; 3], vec![Placeholder])?;
        let client = execution_client();
        let inputs = [
            MixedValue::Array(vec![1.0, 2.0, 0.0, 0.0], vec![4]),
            MixedValue::Array(vec![3.0, 4.0], vec![2]),
            MixedValue::Array(vec![5.0, 6.0, 7.0, 0.0, 0.0, 0.0, 0.0, 0.0], vec![8]),
        ];
        assert_eq!(
            execute_mixed_program(client, &program, &inputs, &[2, 2], None)?,
            vec![MixedValue::Array(vec![9.0, 12.0], vec![2]), MixedValue::Dimension(2)],
        );
        let error = execute_mixed_program(client, &program, &inputs, &[2, 3], None).unwrap_err().to_string();
        assert_eq!(
            error,
            "assertion failed: input dimension `n` must have one extent at the entry of `region`; expected=2, actual=3",
        );
        Ok(())
    }

    #[test]
    fn test_guard_operation_lower_renames_values_to_retained_identities() -> Result<(), Error> {
        // `[f64[m], f64[k]]` entering `[f64[n], f64[n]]` with a retained `m` checks `m = k` without an exact extent and
        // returns both values at `f64[m]`. The value of `k`, whose physical bound is larger, is sliced down to the
        // bound of `m` and keeps its runtime size, so their sum is well typed.
        let wide = DimensionBounds::positive(Some(9))?;
        let n = DimensionType::new("n", wide);
        let m = DimensionType::new("m", DimensionBounds::positive(Some(5))?);
        let k = DimensionType::new("k", wide);
        let vector = |dimension: &DimensionType| -> Type {
            ArrayType::new(DataType::F64, Shape::new(vec![dimension.simplified_dimension()])).into()
        };
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let first = builder.add_input(vector(&m));
        let second = builder.add_input(vector(&k));
        let guard =
            GuardOperation::new("region", vec![vector(&n), vector(&n)]).with_retained_identities(vec![m.to_variable()]);
        let outputs = builder.add_instruction(guard, Vec::new(), vec![first, second], None)?.to_vec();
        assert_eq!(builder.atoms()[outputs[1].index()].r#type().as_ref(), &vector(&m));
        let sum = builder.add_instruction(AddOperation::<ArrayType>::new(), Vec::new(), outputs, None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![sum], vec![Placeholder; 2], vec![Placeholder])?;
        let client = execution_client();
        let inputs = [
            MixedValue::Array(vec![1.0, 2.0, 0.0, 0.0], vec![4]),
            MixedValue::Array(vec![3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0], vec![8]),
        ];
        assert_eq!(
            execute_mixed_program(client, &program, &inputs, &[2, 2], None)?,
            vec![MixedValue::Array(vec![4.0, 6.0], vec![2]), MixedValue::Dimension(2)],
        );
        let error = execute_mixed_program(client, &program, &inputs, &[2, 3], None).unwrap_err().to_string();
        assert_eq!(
            error,
            "assertion failed: input dimension `n` must have one extent at the entry of `region`; expected=2, actual=3",
        );
        Ok(())
    }

    #[test]
    fn test_guard_operation_lower_orders_bounded_conversions_after_the_check() -> Result<(), Error> {
        let client = execution_client();
        for array_ir in [false, true] {
            // Both members fit the declared bound. Only the guard proves that the wider member fits the retained
            // member's smaller physical buffer, so an invalid extent of 6 must fail before it can be restored on bound
            // 4.
            let wide = DimensionBounds::positive(Some(9))?;
            let declared = DimensionType::new("n", wide);
            let retained = DimensionType::new("m", DimensionBounds::positive(Some(5))?);
            let other = DimensionType::new("k", wide);
            let vector = |dimension: &DimensionType| {
                ArrayType::new(DataType::F64, Shape::new(vec![dimension.simplified_dimension()]))
            };
            let input_types = vec![vector(&retained), vector(&other)];
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let first = builder.add_input(ReferenceType::new(input_types[0].clone()).into());
            let second = builder.add_input(ReferenceType::new(input_types[1].clone()).into());
            let reads = [first, second]
                .into_iter()
                .map(|reference| {
                    Ok(builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None)?[0])
                })
                .collect::<Result<Vec<_>, Error>>()?;
            let guard: Operation = if array_ir {
                GuardOperation::<Type>::new("region", vec![vector(&declared).into(), vector(&declared).into()])
                    .with_retained_identities(vec![retained.to_variable()])
                    .into()
            } else {
                GuardOperation::<ArrayType>::new("region", vec![vector(&declared), vector(&declared)])
                    .with_retained_identities(vec![retained.to_variable()])
                    .into()
            };
            let guarded = builder.add_instruction(guard, Vec::new(), reads, None)?.to_vec();
            let sum = builder.add_instruction(AddOperation::<ArrayType>::new(), Vec::new(), guarded, None)?[0];
            let source =
                builder.build::<Vec<Constant>, Vec<Constant>>(vec![sum], vec![Placeholder; 2], vec![Placeholder])?;
            // Exercise the public specialization and reference discharge boundaries before differentiating and
            // lowering. These read-only external bindings become the two explicit initial state array inputs.
            let context = TracingContext::<Constant, Operation>::new();
            let inputs = source.input_types().into_owned().into_iter().map(PartialValue::Unknown).collect::<Vec<_>>();
            let evaluation = source.partially_evaluate_in_context(&context, &inputs)?;
            let discharged = evaluation.program().clone().discharge_references::<ArrayReferenceDischarge>(0)?;
            assert_eq!(discharged.external_reference_bindings().len(), 2);
            assert!(discharged.external_reference_bindings().iter().all(|binding| binding.output_index().is_none()));
            let program = discharged.program();
            let module = program.to_rendered_mlir(
                "main",
                &ProgramLoweringOptions::new()
                    .without_pruning()
                    .with_input_types(&input_types)
                    .with_output_types(&vec![vector(&retained)]),
            )?;
            // Both members pass one barrier together with the assertion token, so the bounded conversion of the wider
            // member and the addition follow the check.
            assert_eq!(
                module,
                indoc! {"
                    module {
                      func.func @main(%arg0: tensor<4xf64>, %arg1: tensor<8xf64>, %arg2: tensor<i32>, %arg3: \
                          tensor<i32>) -> (tensor<?xf64, #stablehlo.bounds<4>>, tensor<i64>) {
                        %0 = stablehlo.set_dimension_size %arg0, %arg2, dim = 0 : (tensor<4xf64>, tensor<i32>) -> \
                            tensor<?xf64, #stablehlo.bounds<4>>
                        %1 = stablehlo.set_dimension_size %arg1, %arg3, dim = 0 : (tensor<8xf64>, tensor<i32>) -> \
                            tensor<?xf64, #stablehlo.bounds<8>>
                        %2 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?xf64, #stablehlo.bounds<4>>) -> \
                            tensor<i32>
                        %3 = stablehlo.convert %2 : (tensor<i32>) -> tensor<i64>
                        %4 = stablehlo.get_dimension_size %1, dim = 0 : (tensor<?xf64, #stablehlo.bounds<8>>) -> \
                            tensor<i32>
                        %5 = stablehlo.convert %4 : (tensor<i32>) -> tensor<i64>
                        %6 = stablehlo.compare EQ, %5, %3, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                        %7 = stablehlo.after_all  : !stablehlo.token
                        %8 = stablehlo.custom_call @ryft.assert(%6, %3, %5, %7) {api_version = 4 : i32, backend_config \
                            = {kind = \"generic\", label_0 = \"expected\", label_1 = \"actual\", label_count = 2 : \
                            i64, message = \"input dimension `n` must have one extent at the entry of `region`\"}, \
                            has_side_effect = true} : (tensor<i1>, tensor<i64>, tensor<i64>, !stablehlo.token) -> \
                            !stablehlo.token
                        %9:3 = stablehlo.optimization_barrier %0, %1, %8 : tensor<?xf64, #stablehlo.bounds<4>>, \
                            tensor<?xf64, #stablehlo.bounds<8>>, !stablehlo.token
                        %10 = stablehlo.get_dimension_size %9#1, dim = 0 : (tensor<?xf64, #stablehlo.bounds<8>>) -> \
                            tensor<i32>
                        %c = stablehlo.constant dense<8> : tensor<i32>
                        %11 = stablehlo.set_dimension_size %9#1, %c, dim = 0 : (tensor<?xf64, #stablehlo.bounds<8>>, \
                            tensor<i32>) -> tensor<8xf64>
                        %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                        %12 = stablehlo.pad %11, %cst, low = [0], high = [-4], interior = [0] : (tensor<8xf64>, \
                            tensor<f64>) -> tensor<4xf64>
                        %13 = stablehlo.set_dimension_size %12, %10, dim = 0 : (tensor<4xf64>, tensor<i32>) -> \
                            tensor<?xf64, #stablehlo.bounds<4>>
                        %14 = stablehlo.add %9#0, %13 : tensor<?xf64, #stablehlo.bounds<4>>
                        %15 = stablehlo.get_dimension_size %14, dim = 0 : (tensor<?xf64, #stablehlo.bounds<4>>) -> \
                            tensor<i32>
                        %16 = stablehlo.convert %15 : (tensor<i32>) -> tensor<i64>
                        return %14, %16 : tensor<?xf64, #stablehlo.bounds<4>>, tensor<i64>
                      }
                    }
                "},
            );

            let inputs = [
                MixedValue::Array(vec![1.0, 2.0, 0.0, 0.0], vec![4]),
                MixedValue::Array(vec![3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 0.0, 0.0], vec![8]),
            ];
            assert_eq!(
                execute_mixed_program(client, program, &inputs, &[2, 2], None)?,
                vec![MixedValue::Array(vec![4.0, 6.0], vec![2]), MixedValue::Dimension(2)],
            );
            let error = execute_mixed_program(client, program, &inputs, &[2, 6], None).unwrap_err().to_string();
            assert_eq!(
                error,
                "assertion failed: input dimension `n` must have one extent at the entry of `region`; \
                 expected=2, actual=6",
            );

            // The tangent cast has its own data input. The converted primal proof must remain a dependency even
            // though it is not numerically used, and that proof already depends on the assertion token. The homogeneous
            // tangent cast is witnessed by the primal input and the converted primal themselves, whereas the array IR
            // one is witnessed by their extents, read as first-class dimensions with `dimension_size`, of which the
            // second one still depends on the proof.
            let jvp = program.jvp()?;
            let expected_jvp = if array_ir {
                indoc! {"
                    lambda %0:f64[m], %1:f64[k], %2:f64[m], %3:f64[k] .
                    let %4:f64[m], %5:f64[m] = guard [boundary=\"region\", declared_types=[f64[n], f64[n]], \
                        retained_identities=[m]] %0 %1
                        %6:f64[m] = cast [type=f64[m], inputs=[f64[m], f64[m]]] %2 %4
                        %7:dimension<k ∈ [1, 9)> = dimension_size [axis=0] %1
                        %8:dimension<m ∈ [1, 5)> = dimension_size [axis=0] %5
                        %9:f64[m] = cast [type=f64[m], inputs=[f64[k], dimension<k ∈ [1, 9)>, dimension<m ∈ [1, 5)>]] \
                            %3 %7 %8
                        %10:f64[m] = add %4 %5
                        %11:f64[m] = add %6 %9
                    in (%10, %11)"}
            } else {
                indoc! {"
                    lambda %0:f64[m], %1:f64[k], %2:f64[m], %3:f64[k] .
                    let %4:f64[m], %5:f64[m] = guard [boundary=\"region\", declared_types=[f64[n], f64[n]], \
                        retained_identities=[m]] %0 %1
                        %6:f64[m] = cast [type=f64[m], inputs=[f64[m], f64[m]]] %2 %4
                        %7:f64[m] = cast [type=f64[m], inputs=[f64[k], f64[k], f64[m]]] %3 %1 %5
                        %8:f64[m] = add %4 %5
                        %9:f64[m] = add %6 %7
                    in (%8, %9)"}
            };
            assert_eq!(jvp.to_string(), expected_jvp);
            let tangent_module = jvp.to_rendered_mlir(
                "main",
                &ProgramLoweringOptions::new()
                    .without_pruning()
                    .with_input_types(&vec![
                        input_types[0].clone(),
                        input_types[1].clone(),
                        input_types[0].clone(),
                        input_types[1].clone(),
                    ])
                    .with_output_types(&vec![vector(&retained), vector(&retained)]),
            )?;
            let expected_tangent_module = if array_ir {
                indoc! {"
                    module {
                      func.func @main(%arg0: tensor<4xf64>, %arg1: tensor<8xf64>, %arg2: tensor<4xf64>, %arg3: \
                          tensor<8xf64>, %arg4: tensor<i32>, %arg5: tensor<i32>, %arg6: tensor<i32>, %arg7: \
                          tensor<i32>) -> (tensor<?xf64, #stablehlo.bounds<4>>, tensor<?xf64, #stablehlo.bounds<4>>, \
                          tensor<i64>, tensor<i64>) {
                        %0 = stablehlo.set_dimension_size %arg0, %arg4, dim = 0 : (tensor<4xf64>, tensor<i32>) -> \
                            tensor<?xf64, #stablehlo.bounds<4>>
                        %1 = stablehlo.set_dimension_size %arg1, %arg5, dim = 0 : (tensor<8xf64>, tensor<i32>) -> \
                            tensor<?xf64, #stablehlo.bounds<8>>
                        %2 = stablehlo.set_dimension_size %arg2, %arg6, dim = 0 : (tensor<4xf64>, tensor<i32>) -> \
                            tensor<?xf64, #stablehlo.bounds<4>>
                        %3 = stablehlo.set_dimension_size %arg3, %arg7, dim = 0 : (tensor<8xf64>, tensor<i32>) -> \
                            tensor<?xf64, #stablehlo.bounds<8>>
                        %4 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?xf64, #stablehlo.bounds<4>>) -> \
                            tensor<i32>
                        %5 = stablehlo.convert %4 : (tensor<i32>) -> tensor<i64>
                        %6 = stablehlo.get_dimension_size %1, dim = 0 : (tensor<?xf64, #stablehlo.bounds<8>>) -> \
                            tensor<i32>
                        %7 = stablehlo.convert %6 : (tensor<i32>) -> tensor<i64>
                        %8 = stablehlo.compare EQ, %7, %5, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                        %9 = stablehlo.after_all  : !stablehlo.token
                        %10 = stablehlo.custom_call @ryft.assert(%8, %5, %7, %9) {api_version = 4 : i32, \
                            backend_config = {kind = \"generic\", label_0 = \"expected\", label_1 = \"actual\", \
                            label_count = 2 : i64, message = \"input dimension `n` must have one extent at the entry \
                            of `region`\"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, tensor<i64>, \
                            !stablehlo.token) -> !stablehlo.token
                        %11:3 = stablehlo.optimization_barrier %0, %1, %10 : tensor<?xf64, #stablehlo.bounds<4>>, \
                            tensor<?xf64, #stablehlo.bounds<8>>, !stablehlo.token
                        %12 = stablehlo.get_dimension_size %11#1, dim = 0 : (tensor<?xf64, #stablehlo.bounds<8>>) -> \
                            tensor<i32>
                        %c = stablehlo.constant dense<8> : tensor<i32>
                        %13 = stablehlo.set_dimension_size %11#1, %c, dim = 0 : (tensor<?xf64, #stablehlo.bounds<8>>, \
                            tensor<i32>) -> tensor<8xf64>
                        %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                        %14 = stablehlo.pad %13, %cst, low = [0], high = [-4], interior = [0] : (tensor<8xf64>, \
                            tensor<f64>) -> tensor<4xf64>
                        %15 = stablehlo.set_dimension_size %14, %12, dim = 0 : (tensor<4xf64>, tensor<i32>) -> \
                            tensor<?xf64, #stablehlo.bounds<4>>
                        %16:2 = stablehlo.optimization_barrier %2, %11#0 : tensor<?xf64, #stablehlo.bounds<4>>, \
                            tensor<?xf64, #stablehlo.bounds<4>>
                        %17 = stablehlo.get_dimension_size %1, dim = 0 : (tensor<?xf64, #stablehlo.bounds<8>>) -> \
                            tensor<i32>
                        %18 = stablehlo.convert %17 : (tensor<i32>) -> tensor<i64>
                        %19 = stablehlo.get_dimension_size %15, dim = 0 : (tensor<?xf64, #stablehlo.bounds<4>>) -> \
                            tensor<i32>
                        %20 = stablehlo.convert %19 : (tensor<i32>) -> tensor<i64>
                        %21:3 = stablehlo.optimization_barrier %3, %18, %20 : tensor<?xf64, #stablehlo.bounds<8>>, \
                            tensor<i64>, tensor<i64>
                        %22 = stablehlo.get_dimension_size %21#0, dim = 0 : (tensor<?xf64, #stablehlo.bounds<8>>) -> \
                            tensor<i32>
                        %c_0 = stablehlo.constant dense<8> : tensor<i32>
                        %23 = stablehlo.set_dimension_size %21#0, %c_0, dim = 0 : (tensor<?xf64, \
                            #stablehlo.bounds<8>>, tensor<i32>) -> tensor<8xf64>
                        %cst_1 = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                        %24 = stablehlo.pad %23, %cst_1, low = [0], high = [-4], interior = [0] : (tensor<8xf64>, \
                            tensor<f64>) -> tensor<4xf64>
                        %25 = stablehlo.set_dimension_size %24, %22, dim = 0 : (tensor<4xf64>, tensor<i32>) -> \
                            tensor<?xf64, #stablehlo.bounds<4>>
                        %26 = stablehlo.add %11#0, %15 : tensor<?xf64, #stablehlo.bounds<4>>
                        %27 = stablehlo.add %16#0, %25 : tensor<?xf64, #stablehlo.bounds<4>>
                        %28:2 = stablehlo.optimization_barrier %26, %27 : tensor<?xf64, #stablehlo.bounds<4>>, \
                            tensor<?xf64, #stablehlo.bounds<4>>
                        %29 = stablehlo.get_dimension_size %26, dim = 0 : (tensor<?xf64, #stablehlo.bounds<4>>) -> \
                            tensor<i32>
                        %30 = stablehlo.convert %29 : (tensor<i32>) -> tensor<i64>
                        %31 = stablehlo.get_dimension_size %27, dim = 0 : (tensor<?xf64, #stablehlo.bounds<4>>) -> \
                            tensor<i32>
                        %32 = stablehlo.convert %31 : (tensor<i32>) -> tensor<i64>
                        return %28#0, %28#1, %30, %32 : tensor<?xf64, #stablehlo.bounds<4>>, tensor<?xf64, \
                            #stablehlo.bounds<4>>, tensor<i64>, tensor<i64>
                      }
                    }
                "}
            } else {
                indoc! {"
                    module {
                      func.func @main(%arg0: tensor<4xf64>, %arg1: tensor<8xf64>, %arg2: tensor<4xf64>, %arg3: \
                          tensor<8xf64>, %arg4: tensor<i32>, %arg5: tensor<i32>, %arg6: tensor<i32>, %arg7: \
                          tensor<i32>) -> (tensor<?xf64, #stablehlo.bounds<4>>, tensor<?xf64, #stablehlo.bounds<4>>, \
                          tensor<i64>, tensor<i64>) {
                        %0 = stablehlo.set_dimension_size %arg0, %arg4, dim = 0 : (tensor<4xf64>, tensor<i32>) -> \
                            tensor<?xf64, #stablehlo.bounds<4>>
                        %1 = stablehlo.set_dimension_size %arg1, %arg5, dim = 0 : (tensor<8xf64>, tensor<i32>) -> \
                            tensor<?xf64, #stablehlo.bounds<8>>
                        %2 = stablehlo.set_dimension_size %arg2, %arg6, dim = 0 : (tensor<4xf64>, tensor<i32>) -> \
                            tensor<?xf64, #stablehlo.bounds<4>>
                        %3 = stablehlo.set_dimension_size %arg3, %arg7, dim = 0 : (tensor<8xf64>, tensor<i32>) -> \
                            tensor<?xf64, #stablehlo.bounds<8>>
                        %4 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?xf64, #stablehlo.bounds<4>>) -> \
                            tensor<i32>
                        %5 = stablehlo.convert %4 : (tensor<i32>) -> tensor<i64>
                        %6 = stablehlo.get_dimension_size %1, dim = 0 : (tensor<?xf64, #stablehlo.bounds<8>>) -> \
                            tensor<i32>
                        %7 = stablehlo.convert %6 : (tensor<i32>) -> tensor<i64>
                        %8 = stablehlo.compare EQ, %7, %5, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                        %9 = stablehlo.after_all  : !stablehlo.token
                        %10 = stablehlo.custom_call @ryft.assert(%8, %5, %7, %9) {api_version = 4 : i32, \
                            backend_config = {kind = \"generic\", label_0 = \"expected\", label_1 = \"actual\", \
                            label_count = 2 : i64, message = \"input dimension `n` must have one extent at the entry \
                            of `region`\"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, tensor<i64>, \
                            !stablehlo.token) -> !stablehlo.token
                        %11:3 = stablehlo.optimization_barrier %0, %1, %10 : tensor<?xf64, #stablehlo.bounds<4>>, \
                            tensor<?xf64, #stablehlo.bounds<8>>, !stablehlo.token
                        %12 = stablehlo.get_dimension_size %11#1, dim = 0 : (tensor<?xf64, #stablehlo.bounds<8>>) -> \
                            tensor<i32>
                        %c = stablehlo.constant dense<8> : tensor<i32>
                        %13 = stablehlo.set_dimension_size %11#1, %c, dim = 0 : (tensor<?xf64, #stablehlo.bounds<8>>, \
                            tensor<i32>) -> tensor<8xf64>
                        %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                        %14 = stablehlo.pad %13, %cst, low = [0], high = [-4], interior = [0] : (tensor<8xf64>, \
                            tensor<f64>) -> tensor<4xf64>
                        %15 = stablehlo.set_dimension_size %14, %12, dim = 0 : (tensor<4xf64>, tensor<i32>) -> \
                            tensor<?xf64, #stablehlo.bounds<4>>
                        %16:2 = stablehlo.optimization_barrier %2, %11#0 : tensor<?xf64, #stablehlo.bounds<4>>, \
                            tensor<?xf64, #stablehlo.bounds<4>>
                        %17:3 = stablehlo.optimization_barrier %3, %1, %15 : tensor<?xf64, #stablehlo.bounds<8>>, \
                            tensor<?xf64, #stablehlo.bounds<8>>, tensor<?xf64, #stablehlo.bounds<4>>
                        %18 = stablehlo.get_dimension_size %17#0, dim = 0 : (tensor<?xf64, #stablehlo.bounds<8>>) -> \
                            tensor<i32>
                        %c_0 = stablehlo.constant dense<8> : tensor<i32>
                        %19 = stablehlo.set_dimension_size %17#0, %c_0, dim = 0 : (tensor<?xf64, \
                            #stablehlo.bounds<8>>, tensor<i32>) -> tensor<8xf64>
                        %cst_1 = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                        %20 = stablehlo.pad %19, %cst_1, low = [0], high = [-4], interior = [0] : (tensor<8xf64>, \
                            tensor<f64>) -> tensor<4xf64>
                        %21 = stablehlo.set_dimension_size %20, %18, dim = 0 : (tensor<4xf64>, tensor<i32>) -> \
                            tensor<?xf64, #stablehlo.bounds<4>>
                        %22 = stablehlo.add %11#0, %15 : tensor<?xf64, #stablehlo.bounds<4>>
                        %23 = stablehlo.add %16#0, %21 : tensor<?xf64, #stablehlo.bounds<4>>
                        %24:2 = stablehlo.optimization_barrier %22, %23 : tensor<?xf64, #stablehlo.bounds<4>>, \
                            tensor<?xf64, #stablehlo.bounds<4>>
                        %25 = stablehlo.get_dimension_size %22, dim = 0 : (tensor<?xf64, #stablehlo.bounds<4>>) -> \
                            tensor<i32>
                        %26 = stablehlo.convert %25 : (tensor<i32>) -> tensor<i64>
                        %27 = stablehlo.get_dimension_size %23, dim = 0 : (tensor<?xf64, #stablehlo.bounds<4>>) -> \
                            tensor<i32>
                        %28 = stablehlo.convert %27 : (tensor<i32>) -> tensor<i64>
                        return %24#0, %24#1, %26, %28 : tensor<?xf64, #stablehlo.bounds<4>>, tensor<?xf64, \
                            #stablehlo.bounds<4>>, tensor<i64>, tensor<i64>
                      }
                    }
                "}
            };
            assert_eq!(tangent_module, expected_tangent_module);
            let inputs = [inputs[0].clone(), inputs[1].clone(), inputs[0].clone(), inputs[1].clone()];
            assert_eq!(
                execute_mixed_program(client, &jvp, &inputs, &[2, 2, 2, 2], None)?,
                vec![
                    MixedValue::Array(vec![4.0, 6.0], vec![2]),
                    MixedValue::Array(vec![4.0, 6.0], vec![2]),
                    MixedValue::Dimension(2),
                    MixedValue::Dimension(2),
                ],
            );
            let error = execute_mixed_program(client, &jvp, &inputs, &[2, 6, 2, 6], None).unwrap_err().to_string();
            assert_eq!(
                error,
                "assertion failed: input dimension `n` must have one extent at the entry of `region`; \
                 expected=2, actual=6",
            );
        }
        Ok(())
    }

    #[test]
    fn test_guard_operation_lower_narrow_floats() -> Result<(), Error> {
        // Widening and narrowing guarded values pads their physical buffers. XLA aborts on any `FP6` constant and the
        // exponent-only format has no zero, so their guards must not pad with a zero constant of the data type.
        let wide = DimensionBounds::positive(Some(9))?;
        let n = DimensionType::new("n", wide);
        let m = DimensionType::new("m", DimensionBounds::positive(Some(5))?);
        let k = DimensionType::new("k", wide);
        let vector = |dimension: &DimensionType, data_type| -> Type {
            ArrayType::new(data_type, Shape::new(vec![dimension.simplified_dimension()])).into()
        };
        let client = execution_client();
        let inputs = [
            MixedValue::Array(vec![1.0, 2.0, 0.0, 0.0], vec![4]),
            MixedValue::Array(vec![1.0, 4.0], vec![2]),
            MixedValue::Array(vec![2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], vec![8]),
        ];
        for data_type in [DataType::F4E2M1FN, DataType::F6E2M3FN, DataType::F6E3M2FN, DataType::F8E8M0FNU] {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let convert = |builder: &mut ProgramBuilder<Constant, Operation>, input, data_type| {
                let operation = ConvertElementTypeOperation::<ArrayType>::new(data_type, false);
                Ok::<_, Error>(builder.add_instruction(operation, Vec::new(), vec![input], None)?[0])
            };
            let first = builder.add_input(vector(&m, DataType::F64));
            let first = convert(&mut builder, first, data_type)?;
            let second = builder.add_input(ArrayType::new_static(DataType::F64, [2]).into());
            let second = convert(&mut builder, second, data_type)?;
            let third = builder.add_input(vector(&k, DataType::F64));
            let third = convert(&mut builder, third, data_type)?;
            let guard = GuardOperation::new("region", vec![vector(&n, data_type); 3])
                .with_retained_identities(vec![m.to_variable()]);
            let outputs = builder
                .add_instruction(guard, Vec::new(), vec![first, second, third], None)?
                .to_vec()
                .into_iter()
                .map(|output| convert(&mut builder, output, DataType::F64))
                .collect::<Result<Vec<_>, _>>()?;
            let program =
                builder.build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder; 3], vec![Placeholder; 3])?;
            assert_eq!(
                execute_mixed_program(client, &program, &inputs, &[2, 2], None)?,
                vec![
                    MixedValue::Array(vec![1.0, 2.0], vec![2]),
                    MixedValue::Array(vec![1.0, 4.0], vec![2]),
                    MixedValue::Array(vec![2.0, 1.0], vec![2]),
                    MixedValue::Dimension(2),
                    MixedValue::Dimension(2),
                    MixedValue::Dimension(2),
                ],
                "{data_type}",
            );
            assert_eq!(
                execute_mixed_program(client, &program, &inputs, &[2, 3], None).unwrap_err().to_string(),
                "assertion failed: input dimension `n` must have one extent at the entry of `region`; \
                 expected=2, actual=3",
                "{data_type}",
            );
        }
        Ok(())
    }

    #[test]
    fn test_assertion_lower() -> Result<(), Error> {
        // The first assertion starts the ordered assertion chain and the second one continues it, while the ordered
        // I/O chain stays untouched. Only ranked operands make the call pin row-major layouts.
        let mlir_context = MlirContext::new();
        let location = mlir_context.unknown_location().as_ref();
        let argument_types = [
            ArrayType::scalar(DataType::Boolean).lower(&mlir_context, location)?,
            ArrayType::new_static(DataType::F32, [2, 3]).lower(&mlir_context, location)?,
        ];
        let detached = mlir_context.block(&argument_types.map(|r#type| (r#type, location)));
        let mut block = detached.as_ref();
        let predicate = block.argument(0)?.as_ref();
        let observation = block.argument(1)?.as_ref();
        let assertion = Assertion::Reshape { input_rank: 0 };
        let mut effect_tokens = EffectTokens::default();
        assertion.lower(predicate, &[], &mut effect_tokens, &mut block, location)?;
        assertion.lower(predicate, &[observation], &mut effect_tokens, &mut block, location)?;
        assert!(effect_tokens.get(EffectClass::OrderedIo).is_none());
        let last = block.operations()?.last().transpose()?.map(|operation| operation.result(0)).transpose()?;
        assert!(effect_tokens.ordered_assertion() == last.map(|token| token.as_ref()));
        assert_eq!(
            render_main_function(&mlir_context, detached, &argument_types, location)?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<i1>, %arg1: tensor<2x3xf32>) {
                    %0 = stablehlo.after_all  : !stablehlo.token
                    %1 = stablehlo.custom_call @ryft.assert(%arg0, %0) {api_version = 4 : i32, backend_config = \
                        {input_rank = 0 : i64, kind = \"reshape\"}, has_side_effect = true} : (tensor<i1>, \
                        !stablehlo.token) -> !stablehlo.token
                    %2 = stablehlo.custom_call @ryft.assert(%arg0, %arg1, %1) {api_version = 4 : i32, backend_config = \
                        {input_rank = 0 : i64, kind = \"reshape\"}, has_side_effect = true, operand_layouts = [dense<> \
                        : tensor<0xindex>, dense<[1, 0]> : tensor<2xindex>, dense<> : tensor<0xindex>], result_layouts \
                        = [dense<> : tensor<0xindex>]} : (tensor<i1>, tensor<2x3xf32>, !stablehlo.token) -> \
                        !stablehlo.token
                    return
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_assertion_configuration() -> Result<(), Error> {
        let mlir_context = MlirContext::new();
        for (assertion, expected) in [
            (
                Assertion::Generic { message: "m", labels: vec!["a", "b"] },
                r#"{kind = "generic", label_0 = "a", label_1 = "b", label_count = 2 : i64, message = "m"}"#,
            ),
            (
                Assertion::Elements {
                    message: "m",
                    labels: Vec::new(),
                    failure_limit: NonZeroUsize::MIN,
                    predicate_rank: 2,
                },
                "{failure_limit = 1 : i64, kind = \"elements\", label_count = 0 : i64, message = \"m\", \
                 predicate_rank = 2 : i64}",
            ),
            (
                Assertion::Bounds { dimension: "n", bounds: "[1, 9)" },
                r#"{bounds = "[1, 9)", dimension = "n", kind = "dimension_from_scalar"}"#,
            ),
            (Assertion::Reshape { input_rank: 2 }, r#"{input_rank = 2 : i64, kind = "reshape"}"#),
            (
                Assertion::Pad { axis: 1, low: -2, high: 3, interior: 4 },
                r#"{axis = 1 : i64, high = 3 : i64, interior = 4 : i64, kind = "pad", low = -2 : i64}"#,
            ),
            (Assertion::Concatenate { axis: 1 }, r#"{axis = 1 : i64, kind = "concatenate"}"#),
            (
                Assertion::DynamicSlice { axis: 1, stride: 2 },
                r#"{axis = 1 : i64, kind = "dynamic_slice", stride = 2 : i64}"#,
            ),
            (
                Assertion::Arithmetic { operation: DimensionArithmetic::Pow, left: "n", right: "m" },
                r#"{kind = "dimension_pow", left = "n", right = "m"}"#,
            ),
        ] {
            assert_eq!(assertion.configuration(&mlir_context)?.to_string(), expected);
        }
        Ok(())
    }

    #[test]
    fn test_assertion_from_call_frame() -> Result<(), Error> {
        // Every call frame below carries a false predicate and no observation, so a configuration that is read
        // successfully fails in the handler with a diagnostic of its own kind.
        let module = |configuration: &str| {
            indoc! {r#"
                module {
                  func.func @main() {
                    %predicate = stablehlo.constant dense<false> : tensor<i1>
                    %token = stablehlo.create_token : !stablehlo.token
                    %0 = stablehlo.custom_call @"__TARGET__"(%predicate, %token)
                      {api_version = 4 : i32, backend_config = __CONFIG__, has_side_effect = true}
                      : (tensor<i1>, !stablehlo.token) -> !stablehlo.token
                    return
                  }
                }
            "#}
            .replace("__CONFIG__", configuration)
        };
        let failure = |configuration: &str| match execute_assertion_module(&module(configuration)) {
            Err(Error::Pjrt(PjrtError::InvalidArgument { message, .. })) => message,
            result => panic!("unexpected result for `{configuration}`: {result:?}"),
        };

        // Every variant that `Assertion::lower` writes is read back, including an empty and a non-ASCII string.
        let mlir_context = MlirContext::new();
        for (assertion, expected) in [
            (Assertion::Generic { message: "λ ≥ 0", labels: Vec::new() }, "assertion failed: λ ≥ 0"),
            (Assertion::Generic { message: "", labels: Vec::new() }, "assertion failed: "),
            (
                Assertion::Elements {
                    message: "m",
                    labels: Vec::new(),
                    failure_limit: NonZeroUsize::MIN,
                    predicate_rank: 1,
                },
                "assertion element metadata does not match its inputs",
            ),
            (
                Assertion::Bounds { dimension: "n", bounds: "[0, 5)" },
                "dimension conversion assertion requires one observed extent",
            ),
            (Assertion::Reshape { input_rank: 1 }, "reshape assertion input rank exceeds the number of extents"),
            (
                Assertion::Pad { axis: 0, low: -1, high: 2, interior: 3 },
                "padding assertion requires input and output extents",
            ),
            (
                Assertion::Concatenate { axis: 0 },
                "expected the `ryft.assert` concatenate assertion to receive a result extent and at least one input \
                 extent",
            ),
            (
                Assertion::DynamicSlice { axis: 0, stride: 1 },
                "expected the `ryft.assert` `dynamic_slice` assertion to receive the input extent, start, and size",
            ),
            (
                Assertion::Arithmetic { operation: DimensionArithmetic::Rem, left: "n", right: "m" },
                "expected the `ryft.assert` arithmetic assertion to receive two extents",
            ),
        ] {
            assert_eq!(failure(&assertion.configuration(&mlir_context)?.to_string()), expected);
        }

        // Attributes that the assertion does not use are ignored.
        assert_eq!(
            failure(r#"{kind = "generic", label_count = 0, message = "m", other = 1 : i32}"#),
            "assertion failed: m",
        );

        for (configuration, expected) in [
            (r#"{message = "m"}"#, "missing required `kind` attribute in the `ryft.assert` custom call"),
            (r#"{kind = 1 : i32}"#, "expected the `kind` attribute of `ryft.assert` to be a string"),
            (r#"{kind = "other"}"#, "unsupported `kind` value `other` for `ryft.assert`"),
            (
                r#"{kind = "generic", label_count = 1, message = "m"}"#,
                "missing required `label_0` attribute in the `ryft.assert` custom call",
            ),
            (
                r#"{kind = "reshape", input_rank = "1"}"#,
                "expected the `input_rank` attribute of `ryft.assert` to be a 64-bit signed integer",
            ),
            (
                r#"{kind = "reshape", input_rank = 1 : i32}"#,
                "expected the `input_rank` attribute of `ryft.assert` to be a 64-bit signed integer",
            ),
            (
                r#"{kind = "reshape", input_rank = -1}"#,
                "expected the `input_rank` attribute of `ryft.assert` to be non-negative",
            ),
            (
                r#"{kind = "elements", failure_limit = 0, label_count = 0, message = "m", predicate_rank = 1}"#,
                "invalid assertion failure limit",
            ),
        ] {
            assert_eq!(failure(configuration), expected, "{configuration}");
        }
        Ok(())
    }

    #[test]
    fn test_dimension_arithmetic_from_name() {
        for (operation, name) in [
            (DimensionArithmetic::Add, "dimension_add"),
            (DimensionArithmetic::Sub, "dimension_sub"),
            (DimensionArithmetic::Mul, "dimension_mul"),
            (DimensionArithmetic::Div, "dimension_div"),
            (DimensionArithmetic::Rem, "dimension_rem"),
            (DimensionArithmetic::Pow, "dimension_pow"),
        ] {
            assert_eq!(operation.name(), name);
            assert_eq!(DimensionArithmetic::from_name(name), Some(operation));
        }
        assert_eq!(DimensionArithmetic::from_name("generic"), None);
    }

    #[test]
    fn test_dimension_arithmetic_validate() {
        assert_eq!(DimensionArithmetic::Add.validate("left", 2, "right", 3), Ok(()));
        assert_eq!(DimensionArithmetic::Sub.validate("left", 3, "right", 2), Ok(()));
        assert_eq!(DimensionArithmetic::Mul.validate("left", 2, "right", 3), Ok(()));
        assert_eq!(DimensionArithmetic::Pow.validate("left", 2, "right", 3), Ok(()));
        assert_eq!(DimensionArithmetic::Div.validate("left", 7, "right", 3), Ok(()));
        assert_eq!(DimensionArithmetic::Rem.validate("left", 7, "right", 3), Ok(()));

        // Zero and one fit even when the exponent is too large to pass to `checked_pow`.
        assert_eq!(DimensionArithmetic::Pow.validate("left", 0, "right", i64::MAX), Ok(()));
        assert_eq!(DimensionArithmetic::Pow.validate("left", 1, "right", i64::MAX), Ok(()));
        assert_eq!(
            DimensionArithmetic::Pow.validate("left", 2, "right", 1 << 32),
            Err("dimension arithmetic overflow in `dimension_pow`; got left=2, right=4294967296".to_string()),
        );

        // The signed 64-bit range of the backend bounds the results, so these overflow even where `usize` would not.
        assert_eq!(
            DimensionArithmetic::Add.validate("left", i64::MAX, "right", 1),
            Err("dimension arithmetic overflow in `dimension_add`; got left=9223372036854775807, right=1".to_string()),
        );
        assert_eq!(
            DimensionArithmetic::Mul.validate("left", i64::MAX, "right", 2),
            Err("dimension arithmetic overflow in `dimension_mul`; got left=9223372036854775807, right=2".to_string()),
        );
        assert_eq!(
            DimensionArithmetic::Pow.validate("left", i64::MAX, "right", 2),
            Err("dimension arithmetic overflow in `dimension_pow`; got left=9223372036854775807, right=2".to_string()),
        );

        // Symbolic operand names are reported next to the operand roles.
        assert_eq!(
            DimensionArithmetic::Sub.validate("rows", 2, "columns", 3),
            Err("`dimension_sub` requires left >= right; got left (`rows`)=2, right (`columns`)=3".to_string()),
        );
    }

    #[test]
    fn test_dimension_arithmetic_validate_matches_eager_checked_diagnostics() -> Result<(), ProgramError> {
        // The host callback recomputes each checked predicate, so its wording must match the eager path exactly for
        // the same inputs. These pairs fail on both paths and must render identically. Literal type labels from eager
        // dimensions must be reported as operand roles, just as when a program is traced from eager values. Each eager
        // dimension value is named like the operand that the callback reports.
        let eager_dimension = |name: &str, extent: usize| {
            DimensionValue::new(DimensionType::new(name, DimensionBounds::unbounded()), extent)
        };
        let eager_message = |error: ProgramError| match error.downcast_custom::<DimensionError>() {
            Some(DimensionError::ArithmeticOverflow { message })
            | Some(DimensionError::RequirementViolation { message }) => message.clone(),
            other => panic!("unexpected eager dimension error: {other:?}"),
        };
        let compiled = |operation: DimensionArithmetic, left: i64, right: i64| {
            operation.validate(&left.to_string(), left, &right.to_string(), right).unwrap_err()
        };
        assert_eq!(
            compiled(DimensionArithmetic::Sub, 2, 5),
            eager_message(eager_dimension("left", 2)?.sub(&eager_dimension("right", 5)?).unwrap_err()),
        );
        assert_eq!(
            compiled(DimensionArithmetic::Div, 7, 0),
            eager_message(eager_dimension("left", 7)?.div(&eager_dimension("right", 0)?).unwrap_err()),
        );
        assert_eq!(
            compiled(DimensionArithmetic::Rem, 7, 0),
            eager_message(eager_dimension("left", 7)?.rem(&eager_dimension("right", 0)?).unwrap_err()),
        );
        assert_eq!(
            compiled(DimensionArithmetic::Pow, 3, 64),
            eager_message(eager_dimension("left", 3)?.dimension_pow(&eager_dimension("right", 64)?).unwrap_err()),
        );
        assert_eq!(
            compiled(DimensionArithmetic::Mul, i64::MAX, 3),
            eager_message(eager_dimension("left", i64::MAX as usize)?.mul(&eager_dimension("right", 3)?).unwrap_err()),
        );

        // No pair of `i64` extents overflows the eager `usize` addition, whose result fits in 64 unsigned bits, so the
        // addition overflow has no eager counterpart and only `test_dimension_arithmetic_validate` pins it.
        Ok(())
    }

    #[test]
    fn test_ensure_assertion_handler_registered() -> Result<(), Error> {
        // XLA accepts registering the same handler again.
        let client = cpu_client(1);
        ensure_assertion_handler_is_registered(client)?;
        ensure_assertion_handler_is_registered(client)?;
        Ok(())
    }

    #[test]
    fn test_assertion_runtime_provider() -> Result<(), Error> {
        let provider = assertion_runtime_provider();
        assert_eq!(provider.identifier(), ASSERT_CUSTOM_CALL_TARGET);

        let requirement = RuntimeRequirement::builtin(ASSERT_CUSTOM_CALL_TARGET);
        let module = indoc! {r#"
            module {
              func.func @main() {
                %predicate = stablehlo.constant dense<false> : tensor<i1>
                %observed = stablehlo.constant dense<7> : tensor<i64>
                %token = stablehlo.create_token : !stablehlo.token
                %0 = stablehlo.custom_call @"__TARGET__"(%predicate, %observed, %token)
                  {api_version = 4 : i32, backend_config = {kind = "generic", message = "m", label_count = 1,
                    label_0 = "observed"}, has_side_effect = true}
                  : (tensor<i1>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                return
              }
            }
        "#};
        let client = execution_client();
        for client in [
            client,
            #[cfg(feature = "rocm-10")]
            Platform::Rocm.client(None)?,
        ] {
            // Repeated initialization registers the same handler again, which XLA accepts.
            provider.initialize(client, &requirement)?;
            provider.initialize(client, &requirement)?;

            // Reading the predicate and the observation exercises the client's memory path in the handler.
            assert!(matches!(
                execute_assertion_module_on(client, module),
                Err(Error::Pjrt(PjrtError::InvalidArgument { message, .. }))
                    if message == "assertion failed: m; observed=7",
            ));
        }

        let requirement = RuntimeRequirement::new(ASSERT_CUSTOM_CALL_TARGET, 2)?;
        assert!(matches!(
            provider.initialize(client, &requirement),
            Err(Error::Runtime(RuntimeError::UnsupportedVersion { identifier, version: 2 }))
                if identifier == ASSERT_CUSTOM_CALL_TARGET,
        ));
        Ok(())
    }

    #[test]
    fn test_lower_output_extent_validation() -> Result<(), Error> {
        // Type inference refined both occurrences of `n` to 3. The symbolic extent input is checked once even though it
        // sizes two axes, and the conjunction of the emitted predicates is the returned validation.
        let bounds = DimensionBounds::positive(Some(8))?;
        let n = DimensionType::new("n", bounds);
        let declared_types = vec![ArrayType::new(DataType::F32, Shape::new(vec![n.simplified_dimension()])); 2];
        let output_types = vec![ArrayType::new_static(DataType::F32, [3]); 2];
        let symbolic = Type::from(DimensionType::new("m", bounds));
        let exact = Type::from(DimensionType::from(Dimension::Static(3)));
        let mlir_context = MlirContext::new();
        let location = mlir_context.unknown_location().as_ref();
        let argument_types = [ArrayType::scalar(DataType::I64).lower(&mlir_context, location)?];
        let detached = mlir_context.block(&argument_types.map(|r#type| (r#type, location)));
        let mut block = detached.as_ref();
        let input = block.argument(0)?.as_ref();
        let mut effect_tokens = EffectTokens::default();
        let validation = lower_output_extent_validation(
            &declared_types,
            &[input, input],
            &[symbolic.clone(), symbolic.clone()],
            &output_types,
            &mut effect_tokens,
            &mut block,
            &mlir_context,
            location,
        )?;
        assert!(validation.is_some());
        assert_eq!(
            render_main_function(&mlir_context, detached, &argument_types, location)?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<i64>) {
                    %c = stablehlo.constant dense<3> : tensor<i64>
                    %0 = stablehlo.compare EQ, %arg0, %c, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %1 = stablehlo.after_all  : !stablehlo.token
                    %2 = stablehlo.custom_call @ryft.assert(%0, %arg0, %1) {api_version = 4 : i32, backend_config = \
                        {kind = \"generic\", label_0 = \"n\", label_count = 1 : i64, message = \"input dimension `n` \
                        expected 3\"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, !stablehlo.token) -> \
                        !stablehlo.token
                    return
                  }
                }
            "},
        );

        // An exact extent input already proves the refined extent, so nothing is emitted for it.
        let detached = mlir_context.block(&argument_types.map(|r#type| (r#type, location)));
        let mut block = detached.as_ref();
        let input = block.argument(0)?.as_ref();
        let validation = lower_output_extent_validation(
            &declared_types[..1],
            &[input],
            &[exact],
            &output_types[..1],
            &mut EffectTokens::default(),
            &mut block,
            &mlir_context,
            location,
        )?;
        assert!(validation.is_none());
        assert!(block.operations()?.next().is_none());

        // Every extent input needs a value.
        assert_eq!(
            lower_output_extent_validation(
                &declared_types,
                &[input],
                &[symbolic.clone(), symbolic],
                &output_types,
                &mut EffectTokens::default(),
                &mut block,
                &mlir_context,
                location,
            )
            .map(|_| ())
            .map_err(|error| error.to_string()),
            Err("invalid number of inputs; expected 2 but got 1".to_string()),
        );
        Ok(())
    }

    #[test]
    fn test_validates_output_extents() -> Result<(), Error> {
        let bounds = DimensionBounds::positive(Some(8))?;
        let declared_types = vec![ArrayType::new(
            DataType::F32,
            Shape::new(vec![DimensionType::new("n", bounds).simplified_dimension()]),
        )];
        let symbolic = Type::from(DimensionType::new("m", bounds));
        let exact = Type::from(DimensionType::from(Dimension::Static(3)));
        let refined = vec![Type::from(ArrayType::new_static(DataType::F32, [3]))];
        let unrefined = vec![Type::from(declared_types[0].clone())];

        // A symbolic extent input of an axis that type inference refined to a static extent needs a runtime check, also
        // when other instruction inputs precede the extent inputs.
        assert!(validates_output_extents(&declared_types, std::slice::from_ref(&symbolic), &refined)?);
        assert!(validates_output_extents(&declared_types, &[refined[0].clone(), symbolic.clone()], &refined)?);

        // An exact extent input already proves the refined extent, and axes that remain dynamic need no check.
        assert!(!validates_output_extents(&declared_types, &[exact], &refined)?);
        assert!(!validates_output_extents(&declared_types, &[symbolic], &unrefined)?);

        // An instruction without extent inputs does not size its dynamic axes with them.
        assert!(!validates_output_extents(&declared_types, &[], &refined)?);
        Ok(())
    }

    #[test]
    fn test_lower_guard() -> Result<(), Error> {
        // `[dimension<n>, f64[n]]` entered with a symbolic `dimension<m>` and an exact `f64[2]` needs one runtime
        // check.
        let n = DimensionType::new("n", DimensionBounds::positive(Some(8))?);
        let m = DimensionType::new("m", DimensionBounds::positive(Some(8))?);
        let declared: Vec<Type> =
            vec![n.clone().into(), ArrayType::new(DataType::F64, Shape::new(vec![n.simplified_dimension()])).into()];
        let array_type = ArrayType::new_static(DataType::F64, [2]);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let dimension = builder.add_input(m.into());
        let array = builder.add_input(array_type.clone().into());
        builder.add_instruction(GuardOperation::new("region", declared), Vec::new(), vec![dimension, array], None)?;
        let printed =
            builder.add_instruction(PrintOperation::<ArrayType>::new("value"), Vec::new(), vec![array], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![printed], vec![Placeholder; 2], vec![Placeholder])?;
        let module = program.to_rendered_mlir(
            "main",
            &ProgramLoweringOptions::new()
                .with_input_types(&[ArrayType::scalar(DataType::I64), array_type.clone()])
                .with_output_types(&[array_type]),
        )?;
        // The print's token is the guard assertion's output token, so the print cannot run before the check.
        assert_eq!(
            module,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<i64>, %arg1: tensor<2xf64>) -> tensor<2xf64> {
                    %c = stablehlo.constant dense<2> : tensor<i64>
                    %0 = stablehlo.compare EQ, %c, %arg0, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %1 = stablehlo.after_all  : !stablehlo.token
                    %2 = stablehlo.custom_call @ryft.assert(%0, %arg0, %c, %1) {api_version = 4 : i32, backend_config \
                        = {kind = \"generic\", label_0 = \"expected\", label_1 = \"actual\", label_count = 2 : i64, \
                        message = \"input dimension `n` must have one extent at the entry of `region`\"}, \
                        has_side_effect = true} : (tensor<i1>, tensor<i64>, tensor<i64>, !stablehlo.token) -> \
                        !stablehlo.token
                    %3:3 = stablehlo.optimization_barrier %arg0, %arg1, %2 : tensor<i64>, tensor<2xf64>, \
                        !stablehlo.token
                    %4 = stablehlo.custom_call @ryft.print(%arg1, %2) {api_version = 4 : i32, backend_config = {label \
                        = \"value\"}, has_side_effect = true, operand_layouts = [dense<0> : tensor<1xindex>, dense<> : \
                        tensor<0xindex>], result_layouts = [dense<> : tensor<0xindex>]} : (tensor<2xf64>, \
                        !stablehlo.token) -> !stablehlo.token
                    return %arg1 : tensor<2xf64>
                  }
                }
            "},
        );

        let client = execution_client();
        ensure_print_handler_is_registered(client)?;
        let values = MixedValue::Array(vec![1.0, 2.0], vec![2]);
        assert_eq!(
            execute_mixed_program(client, &program, &[MixedValue::Dimension(2), values.clone()], &[], None)?,
            vec![values.clone()],
        );
        let error = execute_mixed_program(client, &program, &[MixedValue::Dimension(5), values], &[], None)
            .unwrap_err()
            .to_string();
        assert_eq!(
            error,
            "assertion failed: input dimension `n` must have one extent at the entry of `region`; expected=5, actual=2",
        );
        Ok(())
    }

    #[test]
    fn test_lower_guard_orders_later_io_after_preceding_assertions() -> Result<(), Error> {
        // A guard whose declarations are proven emits no check of its own, but it still joins the assertions that
        // precede it into the ordered I/O chain, so a later print of a value that does not consume the guard's output
        // cannot run before those assertions.
        let scalar_type = ArrayType::scalar(DataType::I64);
        let array_type = ArrayType::new_static(DataType::F64, [3]);
        let left_variable = DimensionVariable::new("left", DimensionBounds::new(1, Some(9))?);
        let right_variable = DimensionVariable::new("right", DimensionBounds::new(1, Some(9))?);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let left = builder.add_input(scalar_type.clone().into());
        let right = builder.add_input(scalar_type.clone().into());
        let value = builder.add_input(array_type.clone().into());
        let row = builder.add_input(array_type.clone().into());
        let left_dimension = builder.add_instruction(
            DimensionFromScalarOperation::new(left_variable.into()),
            Vec::new(),
            vec![left],
            None,
        )?[0];
        let right_dimension = builder.add_instruction(
            DimensionFromScalarOperation::new(right_variable.into()),
            Vec::new(),
            vec![right],
            None,
        )?[0];
        let predicate = builder.add_instruction(
            CompareOperation::<Type>::new(ComparisonDirection::LessThanOrEqual),
            Vec::new(),
            vec![left_dimension, right_dimension],
            None,
        )?[0];
        builder.add_instruction(
            AssertOperation::<Type>::new("`left_dimension` <= `right_dimension`"),
            Vec::new(),
            vec![predicate],
            None,
        )?;
        let guarded = builder.add_instruction(
            GuardOperation::new("region", vec![Type::from(array_type.clone())]),
            Vec::new(),
            vec![value],
            None,
        )?[0];
        let printed = builder.add_instruction(PrintOperation::<ArrayType>::new("row"), Vec::new(), vec![row], None)?[0];
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(
            vec![guarded, printed],
            vec![Placeholder; 4],
            vec![Placeholder; 2],
        )?;
        let module = program.to_rendered_mlir("main", &ProgramLoweringOptions::new())?;
        // The guard emits no assertion of its own, but it joins the token of the preceding requirement into the ordered
        // I/O chain, so the print consumes that token.
        assert_eq!(
            module,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<i64>, %arg1: tensor<i64>, %arg2: tensor<3xf64>, %arg3: tensor<3xf64>) \
                      -> (tensor<3xf64>, tensor<3xf64>) {
                    %0 = stablehlo.convert %arg0 : tensor<i64>
                    %c = stablehlo.constant dense<1> : tensor<i64>
                    %1 = stablehlo.compare GE, %0, %c, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %c_0 = stablehlo.constant dense<9> : tensor<i64>
                    %2 = stablehlo.compare LT, %0, %c_0, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %3 = stablehlo.and %1, %2 : tensor<i1>
                    %4 = stablehlo.after_all  : !stablehlo.token
                    %5 = stablehlo.custom_call @ryft.assert(%3, %0, %4) {api_version = 4 : i32, backend_config = \
                        {bounds = \"[1, 9)\", dimension = \"left\", kind = \"dimension_from_scalar\"}, has_side_effect = true} : \
                        (tensor<i1>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                    %6 = stablehlo.convert %arg1 : tensor<i64>
                    %c_1 = stablehlo.constant dense<1> : tensor<i64>
                    %7 = stablehlo.compare GE, %6, %c_1, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %c_2 = stablehlo.constant dense<9> : tensor<i64>
                    %8 = stablehlo.compare LT, %6, %c_2, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %9 = stablehlo.and %7, %8 : tensor<i1>
                    %10 = stablehlo.custom_call @ryft.assert(%9, %6, %5) {api_version = 4 : i32, backend_config = \
                        {bounds = \"[1, 9)\", dimension = \"right\", kind = \"dimension_from_scalar\"}, has_side_effect = true} : \
                        (tensor<i1>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                    %11 = stablehlo.compare LE, %0, %6, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %12 = stablehlo.custom_call @ryft.assert(%11, %10) {api_version = 4 : i32, backend_config = {kind \
                        = \"generic\", label_count = 0 : i64, message = \"`left_dimension` <= `right_dimension`\"}, \
                        has_side_effect = true} : (tensor<i1>, !stablehlo.token) -> !stablehlo.token
                    %13:2 = stablehlo.optimization_barrier %arg2, %12 : tensor<3xf64>, !stablehlo.token
                    %14 = stablehlo.custom_call @ryft.print(%arg3, %12) {api_version = 4 : i32, backend_config = \
                        {label = \"row\"}, has_side_effect = true, operand_layouts = [dense<0> : tensor<1xindex>, \
                        dense<> : tensor<0xindex>], result_layouts = [dense<> : tensor<0xindex>]} : (tensor<3xf64>, \
                        !stablehlo.token) -> !stablehlo.token
                    return %13#0, %arg3 : tensor<3xf64>, tensor<3xf64>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_lower_type_relationship_checks() -> Result<(), Error> {
        // `[f64[3, k], f64[m, 2]]` entering `[f64[n, 2], f64[n, 2]]` needs two checks, because `k` must have the
        // declared extent 2 and `m` must equal the exact first occurrence of `n`. The two static extents of the second
        // axis were already checked when the instruction was typed.
        let bounds = DimensionBounds::positive(Some(5))?;
        let n = DimensionType::new("n", bounds);
        let declared_type =
            ArrayType::new(DataType::F64, Shape::new(vec![n.simplified_dimension(), Dimension::Static(2)]));
        let first_type =
            ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(3), dynamic_dimension("k", Some(5))]));
        let second_type =
            ArrayType::new(DataType::F64, Shape::new(vec![dynamic_dimension("m", Some(5)), Dimension::Static(2)]));
        let mlir_context = MlirContext::new();
        let location = mlir_context.unknown_location().as_ref();
        let argument_types = [first_type.lower(&mlir_context, location)?, second_type.lower(&mlir_context, location)?];
        let detached = mlir_context.block(&argument_types.map(|r#type| (r#type, location)));
        let mut block = detached.as_ref();
        let values = [block.argument(0)?.as_ref(), block.argument(1)?.as_ref()];
        assert!(lower_type_relationship_checks(
            "test",
            "in `test`",
            &[declared_type.clone().into(), declared_type.into()],
            &values,
            &[first_type.clone().into(), second_type.into()],
            &mut EffectTokens::default(),
            &mut block,
            &mlir_context,
            location,
        )?);
        assert_eq!(
            render_main_function(&mlir_context, detached, &argument_types, location)?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<3x?xf64, #stablehlo.bounds<?, 4>>, %arg1: tensor<?x2xf64, \
                      #stablehlo.bounds<4, ?>>) {
                    %0 = stablehlo.get_dimension_size %arg0, dim = 1 : (tensor<3x?xf64, #stablehlo.bounds<?, 4>>) -> \
                        tensor<i32>
                    %1 = stablehlo.convert %0 : (tensor<i32>) -> tensor<i64>
                    %c = stablehlo.constant dense<2> : tensor<i64>
                    %2 = stablehlo.compare EQ, %1, %c, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %3 = stablehlo.after_all  : !stablehlo.token
                    %4 = stablehlo.custom_call @ryft.assert(%2, %c, %1, %3) {api_version = 4 : i32, backend_config = \
                        {kind = \"generic\", label_0 = \"expected\", label_1 = \"actual\", label_count = 2 : i64, \
                        message = \"input dimension `k` must have the declared extent in `test`\"}, has_side_effect = \
                        true} : (tensor<i1>, tensor<i64>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                    %c_0 = stablehlo.constant dense<3> : tensor<i64>
                    %5 = stablehlo.get_dimension_size %arg1, dim = 0 : (tensor<?x2xf64, #stablehlo.bounds<4, ?>>) -> \
                        tensor<i32>
                    %6 = stablehlo.convert %5 : (tensor<i32>) -> tensor<i64>
                    %7 = stablehlo.compare EQ, %6, %c_0, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %8 = stablehlo.custom_call @ryft.assert(%7, %c_0, %6, %4) {api_version = 4 : i32, backend_config = \
                        {kind = \"generic\", label_0 = \"expected\", label_1 = \"actual\", label_count = 2 : i64, \
                        message = \"input dimension `n` must have one extent in `test`\"}, has_side_effect = true} : \
                        (tensor<i1>, tensor<i64>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                    return
                  }
                }
            "},
        );

        // Values that carry one actual identity prove their declared relationship and need no check.
        let declared_type =
            ArrayType::new(DataType::F64, Shape::new(vec![n.simplified_dimension(), dynamic_dimension("p", Some(5))]));
        let argument_types = [first_type.lower(&mlir_context, location)?; 2];
        let detached = mlir_context.block(&argument_types.map(|r#type| (r#type, location)));
        let mut block = detached.as_ref();
        let values = [block.argument(0)?.as_ref(), block.argument(1)?.as_ref()];
        assert!(!lower_type_relationship_checks(
            "test",
            "in `test`",
            &[declared_type.clone().into(), declared_type.into()],
            &values,
            &[first_type.clone().into(), first_type.clone().into()],
            &mut EffectTokens::default(),
            &mut block,
            &mlir_context,
            location,
        )?);
        assert!(block.operations()?.next().is_none());

        // An actual array cannot be checked against a declared dimension.
        assert_eq!(
            lower_type_relationship_checks(
                "test",
                "in `test`",
                &[n.into()],
                &values[..1],
                &[first_type.into()],
                &mut EffectTokens::default(),
                &mut block,
                &mlir_context,
                location,
            )
            .map_err(|error| error.to_string()),
            Err("cannot lower `test`: `test` cannot check actual type `f64[3, k]` against declared type \
                 `dimension<n ∈ [1, 5)>` in `test`"
                .to_string()),
        );
        Ok(())
    }

    #[test]
    fn test_lower_dependency_barrier() -> Result<(), Error> {
        let mlir_context = MlirContext::new();
        let location = mlir_context.unknown_location().as_ref();
        let argument_types = [
            ArrayType::new_static(DataType::F32, [2]).lower(&mlir_context, location)?,
            ArrayType::scalar(DataType::I64).lower(&mlir_context, location)?,
        ];
        let detached = mlir_context.block(&argument_types.map(|r#type| (r#type, location)));
        let mut block = detached.as_ref();
        let values = [block.argument(0)?.as_ref(), block.argument(1)?.as_ref()];

        // Nothing and a single value without a token have no dependencies to add.
        assert!(lower_dependency_barrier(&[], None, &mut block, location)?.is_empty());
        assert!(lower_dependency_barrier(&values[..1], None, &mut block, location)? == values[..1]);
        assert!(block.operations()?.next().is_none());

        // Otherwise one barrier carries the values and the token together, and only the values are returned.
        let token = EffectTokens::default().get_or_create(EffectClass::OrderedAssertion, &mut block, location)?;
        assert_eq!(lower_dependency_barrier(&values[..1], Some(token), &mut block, location)?.len(), 1);
        assert_eq!(lower_dependency_barrier(&values, None, &mut block, location)?.len(), 2);
        assert_eq!(
            render_main_function(&mlir_context, detached, &argument_types, location)?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<2xf32>, %arg1: tensor<i64>) {
                    %0 = stablehlo.after_all  : !stablehlo.token
                    %1:2 = stablehlo.optimization_barrier %arg0, %0 : tensor<2xf32>, !stablehlo.token
                    %2:2 = stablehlo.optimization_barrier %arg0, %arg1 : tensor<2xf32>, tensor<i64>
                    return
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_output_extent_checks() -> Result<(), Error> {
        // Of the three dynamic axes, only `n` needs a check. Its symbolic extent input does not prove the refined
        // extent 3, the exact extent input of `p` proves its refined extent 5, and `q` remains dynamic.
        let bounds = DimensionBounds::positive(Some(8))?;
        let n = DimensionType::new("n", bounds);
        let p = DimensionType::new("p", bounds);
        let q = DimensionType::new("q", bounds);
        let declared_types = vec![
            ArrayType::new(
                DataType::F32,
                Shape::new(vec![n.simplified_dimension(), Dimension::Static(4), p.simplified_dimension()]),
            ),
            ArrayType::new(DataType::F32, Shape::new(vec![q.simplified_dimension()])),
        ];
        let output_types = vec![
            ArrayType::new_static(DataType::F32, [3, 4, 5]),
            ArrayType::new(DataType::F32, Shape::new(vec![q.simplified_dimension()])),
        ];
        let input_types = vec![
            Type::from(DimensionType::new("m", bounds)),
            Type::from(DimensionType::from(Dimension::Static(5))),
            Type::from(q.clone()),
        ];
        assert_eq!(output_extent_checks(&declared_types, &input_types, &output_types)?, vec![(0, &n.to_variable(), 3)]);
        assert_eq!(
            output_extent_checks(&declared_types, &input_types[..2], &output_types).map_err(|error| error.to_string()),
            Err("invalid number of inputs; expected 3 but got 2".to_string()),
        );
        Ok(())
    }

    #[test]
    fn test_lower_assert() -> Result<(), Error> {
        let mlir_context = MlirContext::new();
        let location = mlir_context.unknown_location().as_ref();

        // A scalar assertion observes one-bit integers through byte-wide carriers, and the signed one is negated so
        // that its set bit reads as -1.
        let scalar_types = [
            ArrayType::scalar(DataType::Boolean),
            ArrayType::scalar(DataType::I1),
            ArrayType::scalar(DataType::U1),
            ArrayType::scalar(DataType::F32),
        ];
        let argument_types = [
            scalar_types[0].lower(&mlir_context, location)?,
            scalar_types[1].lower(&mlir_context, location)?,
            scalar_types[2].lower(&mlir_context, location)?,
            scalar_types[3].lower(&mlir_context, location)?,
        ];
        let detached = mlir_context.block(&argument_types.map(|r#type| (r#type, location)));
        let mut block = detached.as_ref();
        let values = [
            block.argument(0)?.as_ref(),
            block.argument(1)?.as_ref(),
            block.argument(2)?.as_ref(),
            block.argument(3)?.as_ref(),
        ];
        lower_assert(
            "scalar check",
            &["signed".to_owned(), "unsigned".to_owned(), "float".to_owned()],
            None,
            &scalar_types,
            &values,
            &mut EffectTokens::default(),
            &mut block,
            &mlir_context,
            location,
        )?;
        assert_eq!(
            render_main_function(&mlir_context, detached, &argument_types, location)?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<i1>, %arg1: tensor<i1>, %arg2: tensor<i1>, %arg3: tensor<f32>) {
                    %0 = stablehlo.convert %arg1 : (tensor<i1>) -> tensor<i8>
                    %1 = stablehlo.negate %0 : tensor<i8>
                    %2 = stablehlo.convert %arg2 : (tensor<i1>) -> tensor<ui8>
                    %3 = stablehlo.after_all  : !stablehlo.token
                    %4 = stablehlo.custom_call @ryft.assert(%arg0, %1, %2, %arg3, %3) {api_version = 4 : i32, \
                        backend_config = {kind = \"generic\", label_0 = \"signed\", label_1 = \"unsigned\", label_2 = \
                        \"float\", label_count = 3 : i64, message = \"scalar check\"}, has_side_effect = true} : \
                        (tensor<i1>, tensor<i8>, tensor<ui8>, tensor<f32>, !stablehlo.token) -> !stablehlo.token
                    return
                  }
                }
            "},
        );

        // A bounded element assertion also passes the logical extents of its condition and pads every dynamic value
        // to its physical bound.
        let predicate_type = ArrayType::new(DataType::Boolean, Shape::new(vec![dynamic_dimension("n", Some(5))]));
        let element_types = [predicate_type.clone(), predicate_type.with_data_type(DataType::U4)];
        let argument_types =
            [element_types[0].lower(&mlir_context, location)?, element_types[1].lower(&mlir_context, location)?];
        let detached = mlir_context.block(&argument_types.map(|r#type| (r#type, location)));
        let mut block = detached.as_ref();
        let values = [block.argument(0)?.as_ref(), block.argument(1)?.as_ref()];
        lower_assert(
            "element check",
            &["value".to_owned()],
            NonZeroUsize::new(2),
            &element_types,
            &values,
            &mut EffectTokens::default(),
            &mut block,
            &mlir_context,
            location,
        )?;

        // Every observation needs a label.
        assert_eq!(
            lower_assert(
                "element check",
                &[],
                None,
                &element_types,
                &values,
                &mut EffectTokens::default(),
                &mut block,
                &mlir_context,
                location,
            )
            .map_err(|error| error.to_string()),
            Err("invalid number of inputs; expected 1 but got 2".to_string()),
        );
        assert_eq!(
            render_main_function(&mlir_context, detached, &argument_types, location)?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<?xi1, #stablehlo.bounds<4>>, %arg1: tensor<?xui4, \
                      #stablehlo.bounds<4>>) {
                    %0 = stablehlo.convert %arg1 : (tensor<?xui4, #stablehlo.bounds<4>>) -> tensor<?xui8, \
                        #stablehlo.bounds<4>>
                    %1 = stablehlo.get_dimension_size %arg0, dim = 0 : (tensor<?xi1, #stablehlo.bounds<4>>) -> \
                        tensor<i32>
                    %2 = stablehlo.convert %1 : (tensor<i32>) -> tensor<i64>
                    %3 = stablehlo.get_dimension_size %arg0, dim = 0 : (tensor<?xi1, #stablehlo.bounds<4>>) -> \
                        tensor<i32>
                    %c = stablehlo.constant dense<4> : tensor<i32>
                    %4 = stablehlo.set_dimension_size %arg0, %c, dim = 0 : (tensor<?xi1, #stablehlo.bounds<4>>, \
                        tensor<i32>) -> tensor<4xi1>
                    %5 = stablehlo.iota dim = 0 : tensor<4xi32>
                    %6 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<i32>) -> tensor<4xi32>
                    %7 = stablehlo.compare LT, %5, %6, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
                    %c_0 = stablehlo.constant dense<false> : tensor<i1>
                    %8 = stablehlo.broadcast_in_dim %c_0, dims = [] : (tensor<i1>) -> tensor<4xi1>
                    %9 = stablehlo.select %7, %4, %8 : tensor<4xi1>, tensor<4xi1>
                    %10 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?xui8, #stablehlo.bounds<4>>) -> \
                        tensor<i32>
                    %c_1 = stablehlo.constant dense<4> : tensor<i32>
                    %11 = stablehlo.set_dimension_size %0, %c_1, dim = 0 : (tensor<?xui8, #stablehlo.bounds<4>>, \
                        tensor<i32>) -> tensor<4xui8>
                    %12 = stablehlo.iota dim = 0 : tensor<4xi32>
                    %13 = stablehlo.broadcast_in_dim %10, dims = [] : (tensor<i32>) -> tensor<4xi32>
                    %14 = stablehlo.compare LT, %12, %13, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
                    %c_2 = stablehlo.constant dense<0> : tensor<ui8>
                    %15 = stablehlo.broadcast_in_dim %c_2, dims = [] : (tensor<ui8>) -> tensor<4xui8>
                    %16 = stablehlo.select %14, %11, %15 : tensor<4xi1>, tensor<4xui8>
                    %17 = stablehlo.after_all  : !stablehlo.token
                    %18 = stablehlo.custom_call @ryft.assert(%9, %16, %2, %17) {api_version = 4 : i32, backend_config \
                        = {failure_limit = 2 : i64, kind = \"elements\", label_0 = \"value\", label_count = 1 : i64, \
                        message = \"element check\", predicate_rank = 1 : i64}, has_side_effect = true, \
                        operand_layouts = [dense<0> : tensor<1xindex>, dense<0> : tensor<1xindex>, dense<> : \
                        tensor<0xindex>, dense<> : tensor<0xindex>], result_layouts = [dense<> : tensor<0xindex>]} : \
                        (tensor<4xi1>, tensor<4xui8>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                    return
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_handle_assertion_for_memory() -> Result<(), Error> {
        // Every call frame below carries a false predicate and one observed extent of 7, unless it says otherwise.
        let module = |configuration: &str| {
            indoc! {r#"
                module {
                  func.func @main() {
                    %predicate = stablehlo.constant dense<false> : tensor<i1>
                    %extent = stablehlo.constant dense<7> : tensor<i64>
                    %token = stablehlo.create_token : !stablehlo.token
                    %0 = stablehlo.custom_call @"__TARGET__"(%predicate, %extent, %token)
                      {api_version = 4 : i32, backend_config = __CONFIG__, has_side_effect = true}
                      : (tensor<i1>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                    return
                  }
                }
            "#}
            .replace("__CONFIG__", configuration)
        };
        let mlir_context = MlirContext::new();
        for (assertion, expected) in [
            (Assertion::Generic { message: "n must hold", labels: vec!["n"] }, "assertion failed: n must hold; n=7"),
            (
                Assertion::Generic { message: "n must hold", labels: vec!["n", "m"] },
                "assertion diagnostic label count does not match its inputs",
            ),
            (
                Assertion::Bounds { dimension: "n", bounds: "[0, 5)" },
                "`dimension_from_scalar` failed: input dimension `n` = 7 is outside its declared bounds [0, 5)",
            ),
            (Assertion::Reshape { input_rank: 2 }, "reshape assertion input rank exceeds the number of extents"),
            (
                Assertion::Pad { axis: 0, low: 0, high: 0, interior: 0 },
                "padding assertion requires input and output extents",
            ),
        ] {
            let configuration = assertion.configuration(&mlir_context)?.to_string();
            assert!(
                matches!(
                    execute_assertion_module(&module(&configuration)),
                    Err(Error::Pjrt(PjrtError::InvalidArgument { message, .. })) if message == expected,
                ),
                "{configuration}",
            );
        }

        // A true predicate passes.
        let configuration =
            Assertion::Bounds { dimension: "n", bounds: "[0, 5)" }.configuration(&mlir_context)?.to_string();
        execute_assertion_module(&module(&configuration).replace("dense<false>", "dense<true>"))?;

        // A call frame must carry a predicate.
        assert!(matches!(
            execute_assertion_module(indoc! {r#"
                module {
                  func.func @main() {
                    %token = stablehlo.create_token : !stablehlo.token
                    %0 = stablehlo.custom_call @"__TARGET__"(%token)
                      {api_version = 4 : i32, backend_config = {kind = "generic"}, has_side_effect = true}
                      : (!stablehlo.token) -> !stablehlo.token
                    return
                  }
                }
            "#}),
            Err(Error::Pjrt(PjrtError::InvalidArgument { message, .. }))
                if message == "expected the `ryft.assert` custom call to receive a predicate",
        ));

        // The start of a dynamic shape slice is a signed or an unsigned index, read exactly.
        let slice_module = |start: &str| {
            indoc! {r#"
                module {
                  func.func @main() {
                    %predicate = stablehlo.constant dense<false> : tensor<i1>
                    %extent = stablehlo.constant dense<4> : tensor<i64>
                    %start = stablehlo.constant __START__
                    %size = stablehlo.constant dense<2> : tensor<i64>
                    %token = stablehlo.create_token : !stablehlo.token
                    %0 = stablehlo.custom_call @"__TARGET__"(%predicate, %extent, %start, %size, %token)
                      {api_version = 4 : i32, backend_config = {axis = 0, kind = "dynamic_slice", stride = 1},
                      has_side_effect = true}
                      : (tensor<i1>, tensor<i64>, __START_TYPE__, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                    return
                  }
                }
            "#}
            .replace("__START__", start)
            .replace("__START_TYPE__", start.split(" : ").nth(1).unwrap_or_default())
        };
        for (start, expected) in [
            ("dense<3> : tensor<i64>", "`dynamic_slice` limit 5 exceeds input axis 0 extent 4"),
            (
                "dense<9223372036854775808> : tensor<ui64>",
                "`dynamic_slice` limit 9223372036854775810 exceeds input axis 0 extent 4",
            ),
            (
                "dense<3> : tensor<i32>",
                "expected the `ryft.assert` index to be a rank-0 `i64` or `u64` buffer, but got a rank-0 `i32` \
                 buffer",
            ),
        ] {
            assert!(
                matches!(
                    execute_assertion_module(&slice_module(start)),
                    Err(Error::Pjrt(PjrtError::InvalidArgument { message, .. })) if message == expected,
                ),
                "{start}",
            );
        }
        Ok(())
    }

    #[test]
    fn test_handle_assertion_for_memory_elements() -> Result<(), Error> {
        // Every call frame below checks the condition `[true, false, false]` with the observation `[1, 2, 3]` and the
        // logical extent `__EXTENT__` of its physical extent 3, and reports at most one failure.
        let module = |extent: i64, predicate_rank: usize| {
            indoc! {r#"
                module {
                  func.func @main() {
                    %predicate = stablehlo.constant dense<[true, false, false]> : tensor<3xi1>
                    %observation = stablehlo.constant dense<[1.0, 2.0, 3.0]> : tensor<3xf32>
                    %extent = stablehlo.constant dense<__EXTENT__> : tensor<i64>
                    %token = stablehlo.create_token : !stablehlo.token
                    %0 = stablehlo.custom_call @"__TARGET__"(%predicate, %observation, %extent, %token)
                      {api_version = 4 : i32, backend_config = {kind = "elements", message = "m", label_count = 1,
                      label_0 = "value", failure_limit = 1, predicate_rank = __RANK__},
                      has_side_effect = true} : (tensor<3xi1>, tensor<3xf32>, tensor<i64>, !stablehlo.token)
                      -> !stablehlo.token
                    return
                  }
                }
            "#}
            .replace("__EXTENT__", &extent.to_string())
            .replace("__RANK__", &predicate_rank.to_string())
        };
        for (extent, predicate_rank, expected) in [
            // Failures past the logical extent are padding and do not count.
            (2, 1, "assertion failed: m; element [1], value=2"),
            (3, 1, "assertion failed: m; element [1], value=2; 1 additional failing elements omitted"),
            (2, 2, "assertion element metadata does not match its inputs"),
            (4, 1, "assertion logical extent exceeds its physical buffer"),
            (-1, 1, "negative assertion logical extent"),
        ] {
            assert!(
                matches!(
                    execute_assertion_module(&module(extent, predicate_rank)),
                    Err(Error::Pjrt(PjrtError::InvalidArgument { message, .. })) if message == expected,
                ),
                "{extent} {predicate_rank}",
            );
        }

        // An empty logical extent passes vacuously.
        execute_assertion_module(&module(0, 1))?;
        Ok(())
    }

    #[test]
    fn test_handle_assertion_for_memory_reshape() {
        assert_eq!(execute_shape_assertion(Assertion::Reshape { input_rank: 1 }, &[4, 2, 2]), Ok(()));
        assert_eq!(execute_shape_assertion(Assertion::Reshape { input_rank: 0 }, &[1]), Ok(()));
        assert_eq!(
            execute_shape_assertion(Assertion::Reshape { input_rank: 3 }, &[0, i64::MAX.into(), 2, 2, 0]),
            Ok(())
        );
        assert_eq!(
            execute_shape_assertion(Assertion::Reshape { input_rank: 1 }, &[4, 3]),
            Err("`reshape` changes the number of elements from 4 to 3".to_string()),
        );
        assert_eq!(
            execute_shape_assertion(Assertion::Reshape { input_rank: 1 }, &[4, 0]),
            Err("`reshape` changes the number of elements from 4 to 0".to_string()),
        );
        assert_eq!(
            execute_shape_assertion(Assertion::Reshape { input_rank: 2 }, &[i64::MAX.into(), 2, 1]),
            Err("`reshape` element count overflows the portable dimension range".to_string()),
        );
        assert_eq!(
            execute_shape_assertion(Assertion::Reshape { input_rank: 2 }, &[0, -1, 0]),
            Err("`reshape` dimensions must be nonnegative".to_string()),
        );
    }

    #[test]
    fn test_handle_assertion_for_memory_reshape_matches_eager_diagnostics() -> Result<(), ProgramError> {
        // The host callback checks the element counts of a dynamic reshape, so it must report a mismatch exactly as the
        // eager dynamic reshape of the same extents does. The negative extent and `i64` overflow diagnostics have no
        // eager counterpart, because eager extents are `usize` values.
        let input = ArrayIrValue::Array(CoreArray::matrix(2, 2, vec![1.0f32, 2.0, 3.0, 4.0])?);
        for output in [&[3usize][..], &[0, 2][..]] {
            let extents = [2, 2].into_iter().chain(output.iter().map(|extent| *extent as i128)).collect::<Vec<_>>();
            assert_eq!(
                execute_shape_assertion(Assertion::Reshape { input_rank: 2 }, &extents),
                Err(eager_message(input.dynamic_reshape_to_sizes(output).unwrap_err())),
            );
        }
        Ok(())
    }

    #[test]
    fn test_handle_assertion_for_memory_pad() {
        assert_eq!(execute_shape_assertion(Assertion::Pad { axis: 0, low: -1, high: 2, interior: 1 }, &[3, 6]), Ok(()));
        assert_eq!(
            execute_shape_assertion(Assertion::Pad { axis: 0, low: 1, high: 2, interior: i64::MAX as usize }, &[0, 3]),
            Ok(())
        );
        assert_eq!(
            execute_shape_assertion(Assertion::Pad { axis: 0, low: 1, high: 2, interior: i64::MAX as usize }, &[1, 4]),
            Ok(())
        );
        assert_eq!(
            execute_shape_assertion(Assertion::Pad { axis: 0, low: -1, high: 2, interior: 1 }, &[3, 5]),
            Err("`pad` output axis 0 has extent 6, but its explicit extent input is 5".to_string()),
        );
        assert_eq!(
            execute_shape_assertion(Assertion::Pad { axis: 1, low: -1, high: 0, interior: 0 }, &[0, 0]),
            Err("`pad` output size is negative (-1) on axis 1".to_string())
        );
        assert_eq!(
            execute_shape_assertion(
                Assertion::Pad { axis: 0, low: 1, high: 0, interior: 0 },
                &[i128::from(i32::MAX), 0]
            ),
            Err("`pad` result extent 2147483648 is outside the native dimension range on axis 0".to_string()),
        );
        assert_eq!(
            execute_shape_assertion(Assertion::Pad { axis: 0, low: 0, high: 0, interior: 0 }, &[-1, 0]),
            Err("`pad` dimensions must be nonnegative on axis 0".to_string())
        );
        assert_eq!(
            execute_shape_assertion(Assertion::Pad { axis: 0, low: i64::MIN, high: i64::MAX, interior: 0 }, &[2, 0]),
            Err("`pad` output axis 0 has extent 1, but its explicit extent input is 0".to_string()),
        );
    }

    #[test]
    fn test_handle_assertion_for_memory_pad_matches_eager_diagnostics() -> Result<(), ProgramError> {
        // The host callback checks the explicit extents of a dynamic pad, so it must report a mismatch and a negative
        // output size exactly as the eager dynamic pad of the same extents and padding does. The native `i32` range
        // is a backend limit with no eager counterpart.
        let padding = ArrayIrValue::Array(CoreArray::scalar(0.0f32)?);
        for (input, output, low, high, interior) in
            [(3usize, 5usize, -1i64, 2i64, 1usize), (2, 3, 1, 1, 0), (0, 2, 1, 2, 3), (2, 0, -3, 0, 0)]
        {
            let eager_input = ArrayIrValue::Array(CoreArray::vector(vec![1.0f32; input])?);
            let eager_output = ArrayIrValue::Dimension(DimensionValue::constant(output)?);
            assert_eq!(
                execute_shape_assertion(
                    Assertion::Pad { axis: 0, low, high, interior },
                    &[input as i128, output as i128]
                ),
                Err(eager_message(
                    eager_input.dynamic_pad(&padding, &[eager_output], &[low], &[high], &[interior]).unwrap_err(),
                )),
            );
        }
        Ok(())
    }

    #[test]
    fn test_handle_assertion_for_memory_concatenate() {
        assert_eq!(execute_shape_assertion(Assertion::Concatenate { axis: 1 }, &[7, 2, 3, 2]), Ok(()));
        assert_eq!(
            execute_shape_assertion(Assertion::Concatenate { axis: 1 }, &[8, 2, 3, 2]),
            Err("`concatenate` result extent must equal the sum of input axis 1 extents; expected 7 but got 8"
                .to_string()),
        );
        assert_eq!(
            execute_shape_assertion(Assertion::Concatenate { axis: 1 }, &[0, i64::MAX.into(), 1]),
            Err("`concatenate` input axis 1 extent sum overflows the portable dimension range".to_string()),
        );
    }

    #[test]
    fn test_handle_assertion_for_memory_dynamic_slice() {
        assert_eq!(execute_shape_assertion(Assertion::DynamicSlice { axis: 1, stride: 2 }, &[8, 1, 3]), Ok(()));
        assert_eq!(execute_shape_assertion(Assertion::DynamicSlice { axis: 1, stride: 2 }, &[8, 8, 0]), Ok(()));
        assert_eq!(
            execute_shape_assertion(Assertion::DynamicSlice { axis: 1, stride: 2 }, &[8, 3, 4]),
            Err("`dynamic_slice` limit 10 exceeds input axis 1 extent 8".to_string()),
        );

        // The span is computed in `usize`, and a one-element window excludes the stride.
        assert_eq!(
            execute_shape_assertion(Assertion::DynamicSlice { axis: 1, stride: i64::MAX as usize }, &[8, 3, 1]),
            Ok(())
        );
        assert_eq!(
            execute_shape_assertion(Assertion::DynamicSlice { axis: 1, stride: 1 << 62 }, &[4, 0, 3]),
            Err(format!("`dynamic_slice` limit {} exceeds input axis 1 extent 4", (1u64 << 63) + 1)),
        );
        assert_eq!(
            execute_shape_assertion(Assertion::DynamicSlice { axis: 1, stride: 1 << 62 }, &[8, 0, 5]),
            Err("`dynamic_slice` span overflows `usize` on axis 1".to_string()),
        );

        // Only a malformed call frame can send a negative size.
        assert_eq!(
            execute_shape_assertion(Assertion::DynamicSlice { axis: 1, stride: 1 }, &[8, 0, -1]),
            Err("`dynamic_slice` size -1 is negative on axis 1".to_string()),
        );

        // Unsigned array starts can exceed the `i64` range, and their limits are computed exactly as `usize` values.
        assert_eq!(
            execute_shape_assertion(
                Assertion::DynamicSlice { axis: 1, stride: 1 },
                &[i64::MAX.into(), i64::MAX.into(), 1]
            ),
            Err(format!("`dynamic_slice` limit {} exceeds input axis 1 extent {}", 1u64 << 63, i64::MAX)),
        );
        assert_eq!(
            execute_shape_assertion(Assertion::DynamicSlice { axis: 1, stride: 1 }, &[4, 1 << 63, 2]),
            Err("`dynamic_slice` limit 9223372036854775810 exceeds input axis 1 extent 4".to_string()),
        );
        assert_eq!(
            execute_shape_assertion(Assertion::DynamicSlice { axis: 1, stride: 1 }, &[4, u64::MAX.into(), 2]),
            Err("`dynamic_slice` limit overflows `usize` on axis 1".to_string()),
        );

        // An array start can be negative, which no window admits.
        assert_eq!(
            execute_shape_assertion(Assertion::DynamicSlice { axis: 1, stride: 1 }, &[8, -1, 2]),
            Err("`dynamic_slice` start -1 is out of bounds for input axis 1 extent 8".to_string()),
        );
    }

    #[test]
    fn test_handle_assertion_for_memory_dynamic_slice_matches_eager_diagnostics() -> Result<(), ProgramError> {
        // The host callback checks the window of a dynamic slice, so it must report an invalid window exactly as the
        // eager dynamic slice does. A negative size can only come from a malformed call frame and has no eager
        // counterpart.
        let input = ArrayIrValue::Array(CoreArray::vector(vec![10i32, 20, 30, 40])?);
        let dimension =
            |extent: usize| Ok::<_, ProgramError>(ArrayIrValue::Dimension(DimensionValue::constant(extent)?));
        let eager = |start: ArrayIrValue<CoreArray>, size: usize, stride: usize, bounds: DynamicSliceBounds| {
            Ok::<_, ProgramError>(eager_message(
                input.dynamic_slice_with_bounds(&[start], &[dimension(size)?], &[stride], bounds).unwrap_err(),
            ))
        };

        // A window that ends past the extent and a negative array start fail under the checked policy.
        assert_eq!(
            execute_shape_assertion(Assertion::DynamicSlice { axis: 0, stride: 1 }, &[4, 3, 2]),
            Err(eager(dimension(3)?, 2, 1, DynamicSliceBounds::Checked)?),
        );
        assert_eq!(
            execute_shape_assertion(Assertion::DynamicSlice { axis: 0, stride: 2 }, &[4, 1, 3]),
            Err(eager(dimension(1)?, 3, 2, DynamicSliceBounds::Checked)?),
        );
        assert_eq!(
            execute_shape_assertion(Assertion::DynamicSlice { axis: 0, stride: 1 }, &[4, -1, 2]),
            Err(eager(ArrayIrValue::Array(CoreArray::scalar(-1i64)?), 2, 1, DynamicSliceBounds::Checked)?),
        );

        // A large stride reaches the limit check, or overflows the span, as in eager execution.
        assert_eq!(
            execute_shape_assertion(Assertion::DynamicSlice { axis: 0, stride: 1 << 62 }, &[4, 0, 3]),
            Err(eager(dimension(0)?, 3, 1 << 62, DynamicSliceBounds::Checked)?),
        );
        assert_eq!(
            execute_shape_assertion(Assertion::DynamicSlice { axis: 0, stride: i64::MAX as usize }, &[4, 4, 1]),
            Err(eager(dimension(4)?, 1, i64::MAX as usize, DynamicSliceBounds::Checked)?),
        );
        assert_eq!(
            execute_shape_assertion(Assertion::DynamicSlice { axis: 0, stride: 1 << 62 }, &[4, 0, 5]),
            Err(eager(dimension(0)?, 5, 1 << 62, DynamicSliceBounds::Checked)?),
        );

        // Unsigned array starts beyond the `i64` range report their exact limit, or its `usize` overflow.
        for start in [1u64 << 63, u64::MAX] {
            assert_eq!(
                execute_shape_assertion(Assertion::DynamicSlice { axis: 0, stride: 1 }, &[4, start.into(), 2]),
                Err(eager(ArrayIrValue::Array(CoreArray::scalar(start)?), 2, 1, DynamicSliceBounds::Checked)?),
            );
        }

        // A clamped span that exceeds the extent fails for every start. The lowering clamps the start to zero before
        // the callback sees it, as the eager path clamps the start 2 to zero.
        assert_eq!(
            execute_shape_assertion(Assertion::DynamicSlice { axis: 0, stride: 1 }, &[4, 0, 6]),
            Err(eager(dimension(2)?, 6, 1, DynamicSliceBounds::Clamp)?),
        );
        Ok(())
    }

    #[test]
    fn test_buffer_element_count() -> Result<(), FfiError> {
        let buffer = ffi_buffer(FfiBufferType::F32, &[], &[2, 3]);
        assert_eq!(buffer_element_count(&ffi_buffer_view(&buffer)?), Ok(6));
        let buffer = ffi_buffer(FfiBufferType::F32, &[], &[]);
        assert_eq!(buffer_element_count(&ffi_buffer_view(&buffer)?), Ok(1));
        for dimensions in [[2, -1], [i64::MAX, 4]] {
            let buffer = ffi_buffer(FfiBufferType::F32, &[], &dimensions);
            assert!(matches!(
                buffer_element_count(&ffi_buffer_view(&buffer)?),
                Err(FfiError::InvalidArgument { message, .. }) if message == "invalid assertion buffer dimensions",
            ));
        }
        Ok(())
    }

    #[test]
    fn test_buffer_bytes() {
        let source = [4u8, 7];
        assert_eq!(
            buffer_bytes(
                &[(source.as_ptr().cast_mut().cast(), 2), (std::ptr::null_mut(), 0)],
                AssertionBufferMemory::Host,
            ),
            Ok(vec![vec![4, 7], Vec::new()]),
        );
        assert!(matches!(
            buffer_bytes(&[(std::ptr::null_mut(), 1)], AssertionBufferMemory::Host),
            Err(FfiError::InvalidArgument { message, .. })
                if message == "encountered a null scalar buffer in `ryft.assert`",
        ));

        // A size that no slice can have is rejected before any memory is read.
        assert!(matches!(
            buffer_bytes(&[(source.as_ptr().cast_mut().cast(), isize::MAX as usize + 1)], AssertionBufferMemory::Host),
            Err(FfiError::InvalidArgument { message, .. })
                if message == "`ryft.assert` buffer exceeds the maximum slice length",
        ));
    }

    #[test]
    fn test_observation_byte_count() {
        assert_eq!(observation_byte_count(FfiBufferType::Predicate), Ok(1));
        assert_eq!(observation_byte_count(FfiBufferType::U4), Ok(1));
        assert_eq!(observation_byte_count(FfiBufferType::BF16), Ok(2));
        assert_eq!(observation_byte_count(FfiBufferType::U32), Ok(4));
        assert_eq!(observation_byte_count(FfiBufferType::F64), Ok(8));
        assert!(matches!(
            observation_byte_count(FfiBufferType::C64),
            Err(FfiError::InvalidArgument { message, .. }) if message == "unsupported assertion observation type `c64`",
        ));
    }

    #[test]
    fn test_element_offset() {
        assert_eq!(element_offset(&[1, 2], &[3, 5]), Ok(7));
        assert_eq!(element_offset(&[], &[]), Ok(0));
        assert!(matches!(
            element_offset(&[1], &[3, 5]),
            Err(FfiError::InvalidArgument { message, .. })
                if message == "assertion element index rank does not match its buffer",
        ));
        assert!(matches!(
            element_offset(&[3, 2], &[3, 5]),
            Err(FfiError::InvalidArgument { message, .. })
                if message == "assertion element index exceeds its physical buffer",
        ));
        assert!(matches!(
            element_offset(&[0], &[-1]),
            Err(FfiError::InvalidArgument { message, .. }) if message == "negative assertion buffer extent",
        ));
    }

    #[test]
    fn test_format_observation() {
        // Sub-byte integers are sign or zero extended from their low bits, and floats render as the reference backend
        // renders them, including signed zeros, infinities, and NaN.
        for (r#type, bytes, expected) in [
            (FfiBufferType::Predicate, vec![1], "true"),
            (FfiBufferType::I1, vec![1], "-1"),
            (FfiBufferType::I2, vec![2], "-2"),
            (FfiBufferType::I4, vec![8], "-8"),
            (FfiBufferType::U1, vec![1], "1"),
            (FfiBufferType::U2, vec![3], "3"),
            (FfiBufferType::U4, vec![15], "15"),
            (FfiBufferType::I8, vec![0x80], "-128"),
            (FfiBufferType::U8, vec![0x80], "128"),
            (FfiBufferType::I16, i16::MIN.to_ne_bytes().to_vec(), "-32768"),
            (FfiBufferType::U16, u16::MAX.to_ne_bytes().to_vec(), "65535"),
            (FfiBufferType::I32, i32::MIN.to_ne_bytes().to_vec(), "-2147483648"),
            (FfiBufferType::U32, u32::MAX.to_ne_bytes().to_vec(), "4294967295"),
            (FfiBufferType::I64, i64::MIN.to_ne_bytes().to_vec(), "-9223372036854775808"),
            (FfiBufferType::U64, u64::MAX.to_ne_bytes().to_vec(), "18446744073709551615"),
            (FfiBufferType::F16, half::f16::from_f32(-0.5).to_bits().to_ne_bytes().to_vec(), "-0.5"),
            (FfiBufferType::BF16, half::bf16::from_f32(0.5).to_bits().to_ne_bytes().to_vec(), "0.5"),
            (FfiBufferType::F32, (-0.0f32).to_ne_bytes().to_vec(), "-0"),
            (FfiBufferType::F32, f32::NAN.to_ne_bytes().to_vec(), "NaN"),
            (FfiBufferType::F64, f64::INFINITY.to_ne_bytes().to_vec(), "inf"),
        ] {
            assert_eq!(format_observation(r#type, &bytes), Ok(expected.to_owned()), "{type}");
        }
        assert!(matches!(
            format_observation(FfiBufferType::F32, &[0; 2]),
            Err(FfiError::InvalidArgument { message, .. })
                if message == "expected a `f32` assertion observation of 4 bytes but got 2 bytes",
        ));
        assert!(matches!(
            format_observation(FfiBufferType::C64, &[0; 8]),
            Err(FfiError::InvalidArgument { message, .. }) if message == "unsupported assertion observation type `c64`",
        ));
    }

    #[test]
    fn test_scalar_predicate() -> Result<(), FfiError> {
        for (byte, expected) in [(0u8, false), (1, true)] {
            let buffer = ffi_buffer(FfiBufferType::Predicate, &[byte], &[]);
            assert_eq!(scalar_predicate(&ffi_buffer_view(&buffer)?, AssertionBufferMemory::Host), Ok(expected),);
        }
        for (r#type, dimensions) in [(FfiBufferType::U8, &[][..]), (FfiBufferType::Predicate, &[1][..])] {
            let buffer = ffi_buffer(r#type, &[1], dimensions);
            assert!(matches!(
                scalar_predicate(&ffi_buffer_view(&buffer)?, AssertionBufferMemory::Host),
                Err(FfiError::InvalidArgument { message, .. })
                    if message == "expected the `ryft.assert` predicate to be a rank-0 predicate buffer",
            ));
        }

        let buffer = XLA_FFI_Buffer { data: std::ptr::null_mut(), ..ffi_buffer(FfiBufferType::Predicate, &[], &[]) };
        assert!(matches!(
            scalar_predicate(&ffi_buffer_view(&buffer)?, AssertionBufferMemory::Host),
            Err(FfiError::InvalidArgument { message, .. })
                if message == "encountered a null scalar buffer in `ryft.assert`",
        ));
        Ok(())
    }

    #[test]
    fn test_scalar_observations() -> Result<(), FfiError> {
        // Observations of different widths are read together and rendered in order.
        let unsigned = u64::MAX.to_ne_bytes();
        let unsigned = ffi_buffer(FfiBufferType::U64, &unsigned, &[]);
        let float = (-0.5f32).to_ne_bytes();
        let float = ffi_buffer(FfiBufferType::F32, &float, &[]);
        let buffers = [ffi_buffer_view(&unsigned)?, ffi_buffer_view(&float)?];
        assert_eq!(
            scalar_observations(&buffers, AssertionBufferMemory::Host),
            Ok(vec!["18446744073709551615".to_owned(), "-0.5".to_owned()]),
        );

        let vector = ffi_buffer(FfiBufferType::U8, &[1, 2], &[2]);
        assert!(matches!(
            scalar_observations(&[ffi_buffer_view(&vector)?], AssertionBufferMemory::Host),
            Err(FfiError::InvalidArgument { message, .. })
                if message == "assertion observations must be rank-0 buffers",
        ));
        Ok(())
    }

    #[test]
    fn test_scalar_extents() -> Result<(), FfiError> {
        let first = 5i64.to_ne_bytes();
        let first = ffi_buffer(FfiBufferType::I64, &first, &[]);
        let second = i64::MIN.to_ne_bytes();
        let second = ffi_buffer(FfiBufferType::I64, &second, &[]);
        let buffers = [ffi_buffer_view(&first)?, ffi_buffer_view(&second)?];
        assert_eq!(scalar_extents(&buffers, AssertionBufferMemory::Host), Ok(vec![5, i64::MIN]));

        let value = 5i32.to_ne_bytes();
        let value = ffi_buffer(FfiBufferType::I32, &value, &[]);
        assert!(matches!(
            scalar_extents(&[ffi_buffer_view(&value)?], AssertionBufferMemory::Host),
            Err(FfiError::InvalidArgument { message, .. })
                if message == "expected the `ryft.assert` observed extent to be a rank-0 `i64` buffer",
        ));
        Ok(())
    }

    #[test]
    fn test_scalar_indices() -> Result<(), FfiError> {
        // Signed and unsigned indices are read together with their exact values.
        let signed = (-3i64).to_ne_bytes();
        let signed = ffi_buffer(FfiBufferType::I64, &signed, &[]);
        let unsigned = u64::MAX.to_ne_bytes();
        let unsigned = ffi_buffer(FfiBufferType::U64, &unsigned, &[]);
        assert_eq!(
            scalar_indices(&[&ffi_buffer_view(&signed)?, &ffi_buffer_view(&unsigned)?], AssertionBufferMemory::Host),
            Ok(vec![-3, u64::MAX.into()]),
        );
        for (r#type, dimensions) in [(FfiBufferType::I32, &[][..]), (FfiBufferType::U64, &[1][..])] {
            let bytes = 0u64.to_ne_bytes();
            let buffer = ffi_buffer(r#type, &bytes, dimensions);
            let rank = dimensions.len();
            assert!(matches!(
                scalar_indices(&[&ffi_buffer_view(&buffer)?], AssertionBufferMemory::Host),
                Err(FfiError::InvalidArgument { message, .. }) if message == format!(
                    "expected the `ryft.assert` index to be a rank-0 `i64` or `u64` buffer, but got a \
                     rank-{rank} `{type}` buffer",
                ),
            ));
        }
        Ok(())
    }
}
