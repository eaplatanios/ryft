use std::borrow::Cow;
use std::fmt::{Debug, Display, Formatter, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex, PoisonError};

use ryft_core::macros::check_count;
use ryft_core::{
    ArrayAddressing, ArrayElement, ArrayType, DataType, EffectClass, PrintOperation, ProgramError, f4e2m1fn, f6e2m3fn,
    f6e3m2fn,
};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::dialects::stable_hlo::{CustomCallApiVersion, CustomCallMemoryLayouts};
use ryft_mlir::{Attribute, Block, Operation as MlirOperation, Value as MlirValue, ValueRef};
use ryft_pjrt::extensions::ffi::{
    FfiAttribute, FfiBuffer, FfiBufferType, FfiCallFrame, FfiError, FfiExecutionStage, FfiHandler, FfiHandlerTraits,
    FfiInput, FfiOutput, FfiTypeId, FfiTypeInformation, FfiUserData, XLA_FFI_CallFrame, XLA_FFI_Error, XLA_FFI_Handler,
};
use ryft_pjrt::{BufferType, Client, Error as PjrtError};

#[cfg(any(feature = "cuda-12", feature = "cuda-13"))]
use ryft_pjrt::extensions::ffi::FfiStream;

use crate::lowering::effects::EffectTokens;
use crate::sessions::effects::EffectCallbackGuard;
use crate::{
    ArrayTypeLoweringExtension, EXECUTION_CONTEXT_OPTION, Error, ExecutionError, ExecutionResources, FromPjrt,
    LowerableOperation, LoweringContext, ORDERED_IO_RUNTIME_IDENTIFIER, ProgramLoweringOperation, RuntimeExtension,
    RuntimeProvider, RuntimeRequirement, ValueRefExtension,
};

#[cfg(any(feature = "cuda-12", feature = "cuda-13"))]
use crate::operations::assertions::copy_cuda_bytes;

/// Name of the XLA custom call target that implements the host callback side of `print` lowering. A lowered
/// [`PrintOperation`] becomes a `stablehlo.custom_call` with the following calling convention, which the FFI handler
/// registered by [`ensure_print_handler_registered`] decodes:
///
///   - `call_target_name` is [`PRINT_CUSTOM_CALL_TARGET`] (i.e., `"ryft.print"`).
///   - `api_version` is `4` (i.e., the typed FFI API version), so that the `backend_config` dictionary entries arrive
///     in the XLA FFI call frame as decoded [`FfiAttribute`]s.
///   - `has_side_effect` is `true`, so that the XLA compiler never elides or reorders the call.
///   - `backend_config` contains the string label to print and may supply the data type of the printed value, when
///     that differs from the element type of the buffer that carries it.
///   - The operands are `[value, token]`, which consist of the dense row-major array value to print followed by
///     a `!stablehlo.token` that orders this print relative to other operations with side effects.
///   - The single result is a `!stablehlo.token` that continues the effect ordering token chain.
///
/// The handler prints the first non-token operand buffer and ignores token operands and results, so it also tolerates
/// the degenerate `[value] -> [token]` shape. A non-token result is rejected before printing.
///
/// The handler writes each line to the [`PrintSink`] of the executing session, or to standard error when the execution
/// carries none. A session attaches its sink only to the programs that declare the `ryft.print` runtime requirement.
/// A lowered [`PrintOperation`] always does, and a hand-written custom call declares it explicitly, as in
/// `CustomCallOperation::new(PRINT_CUSTOM_CALL_TARGET, inputs).with_runtime_requirements([RuntimeRequirement::new(
/// PRINT_CUSTOM_CALL_TARGET, 1)?])?`. Refer to [`CustomCallOperationExtension`](crate::CustomCallOperationExtension)
/// for more information.
pub const PRINT_CUSTOM_CALL_TARGET: &str = "ryft.print";

/// Name of the `backend_config` dictionary entry that carries the label of a [`PRINT_CUSTOM_CALL_TARGET`] custom call.
/// Refer to the documentation of [`PRINT_CUSTOM_CALL_TARGET`] for the full calling convention.
pub const PRINT_LABEL_ATTRIBUTE: &str = "label";

/// Name of the optional `backend_config` dictionary entry that carries the data type of the printed value, which is
/// present when that data type is formatted differently from the element type of the FFI buffer that carries it.
const PRINT_DATA_TYPE_ATTRIBUTE: &str = "data_type";

/// Name of the native type of the execution user data through which the print handler finds the [`PrintSink`] of the
/// executing session. The user data points to an `Arc<dyn PrintSink>`.
const PRINT_SINK_TYPE_NAME: &str = "ryft.print.sink";

/// Native type ID registered under [`PRINT_SINK_TYPE_NAME`], under which an execution context carries a pointer to an
/// `Arc<dyn PrintSink>` that outlives the execution.
pub(crate) const PRINT_SINK_TYPE_ID: FfiTypeId = FfiTypeId::from_name(PRINT_SINK_TYPE_NAME);

/// Destination of the lines that the `print` operations of a [`Session`](crate::Session) write, which
/// [`SessionBuilder::print_sink`](crate::SessionBuilder::print_sink) installs. A session without one writes its lines
/// to the standard error stream, and so does a program that PJRT executes directly, outside of any session.
///
/// Each call of [`Self::write_line`] receives one complete line, of the form `"<label>: <value>"` and without a
/// trailing newline. The lines arrive in the order in which the prints run, which their [`EffectClass`]es constrain.
/// Each device runs its prints on its own thread, so a sink may be called concurrently from several threads, and the
/// device waits for the sink to return. A sink therefore:
///
///   - Should return quickly, because a slow sink delays the device threads that all sessions on its client share.
///   - Must not wait for its session or for arrays that depend on the printing execution. Executing programs,
///     synchronizing, and waiting at or acknowledging effect barriers fail with [`ExecutionError::ReentrantDispatch`],
///     but a read such as [`Array::copy_to_host`](crate::Array::copy_to_host) waits for an execution that cannot
///     complete before the sink returns.
///   - Cannot report errors, so it handles recoverable failures itself. A sink that panics fails its print, and with it
///     the execution, with an error that carries the panic message, and the panic never unwinds into XLA.
///   - Should not own its session or an array of it, because the session owns the sink, and that cycle keeps the
///     session alive forever.
///
/// [`PrintCapture`] collects lines in memory, and every closure of type `Fn(&str) + Send + Sync` is a sink as well.
/// `Arc<S>`, `&S`, and `Box<dyn PrintSink>` are not, so share a sink through a closure that forwards to it (e.g.,
/// `move |line: &str| shared.write_line(line)`).
///
/// # Example
///
/// ```no_run
/// # use ryft_xla::{Error, Session};
/// # fn build() -> Result<Session, Error> {
/// // Prefix every printed line with the name of the job.
/// Session::builder().print_sink(|line: &str| eprintln!("[training] {line}")).build()
/// # }
/// ```
pub trait PrintSink: Send + Sync {
    /// Writes the provided printed `line`, which carries no trailing newline.
    fn write_line(&self, line: &str);
}

impl<F: Fn(&str) + Send + Sync> PrintSink for F {
    #[inline]
    fn write_line(&self, line: &str) {
        self(line)
    }
}

/// [`PrintSink`] that collects the printed lines in memory, so that a program's output can be read back after it runs
/// (e.g., by a test). Clones share one buffer, so a clone that a session writes to collects the lines that the original
/// reads, in the order in which they arrived. Read the lines after the executions that print complete (e.g., after
/// [`Session::synchronize`](crate::Session::synchronize)), because executions are asynchronous.
#[derive(Clone, Default)]
pub struct PrintCapture {
    /// Lines received so far, in the order in which they arrived.
    lines: Arc<Mutex<Vec<String>>>,
}

impl PrintCapture {
    /// Creates a [`PrintCapture`] that has not received any lines.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns a copy of the lines received so far, in the order in which they arrived.
    #[inline]
    pub fn lines(&self) -> Vec<String> {
        self.lines.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    /// Removes and returns the lines received so far, in the order in which they arrived, leaving this capture (and
    /// its clones) empty for the lines that arrive later.
    #[inline]
    pub fn take_lines(&self) -> Vec<String> {
        std::mem::take(&mut *self.lines.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

impl Debug for PrintCapture {
    #[inline]
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("PrintCapture").field("lines", &self.lines()).finish()
    }
}

impl PrintSink for PrintCapture {
    #[inline]
    fn write_line(&self, line: &str) {
        // A sink that panicked while holding the lock cannot leave the buffer partially updated,
        // so poisoning is ignored here.
        self.lines.lock().unwrap_or_else(PoisonError::into_inner).push(line.to_owned());
    }
}

impl LowerableOperation for PrintOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = output_types;

        // `print` is the identity on its data flow output, and its observable effect lowers to a host callback custom
        // call that consumes and produces a StableHLO token, so the effect ordering rides the scope's token chain
        // instead of the value data flow.
        check_count!("input", input_values, 1, ProgramError);
        check_count!("input", input_types, 1, ProgramError);

        context.add_runtime_requirement(RuntimeRequirement::builtin(PRINT_CUSTOM_CALL_TARGET))?;

        let (mut block, mlir_context, location) = (context.block(), context.mlir_context(), context.location());
        let label = self.label();
        let ordered = self.effect_class().is_ordered();
        let value = input_values[0];
        let value_type = &input_types[0];
        let effect_tokens = context.effect_tokens_mut();
        let block = &mut block;

        // Unordered calls retain the registered handler ABI, using a fresh local token with no boundary dependency.
        let mut local_tokens = EffectTokens::default();
        let effect_tokens = if ordered { effect_tokens } else { &mut local_tokens };
        let input_token = effect_tokens.get_or_create(EffectClass::OrderedIo, block, location)?;
        let token_type = mlir_context.stable_hlo_token_type()?;
        let mut attributes = vec![
            mlir_context
                .named_attribute(mlir_context.identifier(PRINT_LABEL_ATTRIBUTE), mlir_context.string_attribute(label)),
        ];

        let data_type = value_type.data_type();
        if matches!(data_type, DataType::Zero | DataType::F4E2M1FN | DataType::F6E2M3FN | DataType::F6E3M2FN) {
            attributes.push(mlir_context.named_attribute(
                mlir_context.identifier(PRINT_DATA_TYPE_ATTRIBUTE),
                mlir_context.string_attribute(data_type.to_string().as_str()),
            ));
        }

        let backend_config = mlir_context.dictionary_attribute(&attributes);
        let value = if data_type == DataType::I1 {
            value.widen_i1_to_i8(block, location)?
        } else {
            // XLA can pack sub-byte elements, and the FFI buffer view does not describe that packing.
            let carrier = match data_type {
                DataType::I2 | DataType::I4 => Some(DataType::I8),
                DataType::U1 | DataType::U2 | DataType::U4 => Some(DataType::U8),
                DataType::F4E2M1FN | DataType::F6E2M3FN | DataType::F6E3M2FN => Some(DataType::F32),
                _ => None,
            };
            if let Some(carrier) = carrier {
                let carrier_type = value_type.clone().with_data_type(carrier).lower(mlir_context, location)?;
                block.append_operation(stable_hlo::convert(value, carrier_type, location)?)?.result(0)?.as_ref()
            } else {
                value
            }
        };

        // An FFI view carries dimensions and an element type. Pin the layout so its bytes are in logical order.
        let memory_layouts = CustomCallMemoryLayouts {
            operands: vec![(0..value_type.rank()).rev().collect(), Vec::new()],
            results: vec![Vec::new()],
        };

        let operation = block.append_operation(stable_hlo::custom_call(
            &[value, input_token],
            PRINT_CUSTOM_CALL_TARGET,
            true,
            Some(backend_config.as_ref()),
            CustomCallApiVersion::TypedFfi,
            &[],
            Some(memory_layouts),
            &[],
            None,
            &[token_type],
            location,
        )?)?;

        effect_tokens.set(EffectClass::OrderedIo, operation.result(0)?.as_ref());

        Ok(vec![input_values[0]])
    }
}

// TODO(eaplatanios): Shouldn't this happen for all sessions at construction time removing the need for a public helper?
//  Is there any performance cost associated with doing that? Also, should this function be renamed if we keep it?
/// Registers the [`PRINT_CUSTOM_CALL_TARGET`] XLA FFI handler with the plugin backing the provided [`Client`], making
/// `stablehlo.custom_call @ryft.print` operations executable by that plugin, together with the native type of the
/// execution user data through which the handler finds the [`PrintSink`] of the executing session. Registration is
/// lazy because it requires a live plugin exposing the FFI extension. It may be repeated (e.g., once per session)
/// because XLA accepts re-registration of an identical type and handler for the same target and platform.
///
/// The handler is selected by the platform reported by the provided client. The CPU handler renders its operand buffer
/// directly from host memory. With a `cuda-*` feature enabled, the CUDA handler copies the operand through the
/// invocation's CUDA stream before rendering it. Other platforms are rejected because these handlers cannot read their
/// buffers. An integration for another platform can provide its own runtime provider and handler.
pub fn ensure_print_handler_registered(client: &Client<'_>) -> Result<(), Error> {
    let platform_name = client.platform_name()?.into_owned();
    if platform_name.eq_ignore_ascii_case("cpu") {
        client.register_ffi_type(PRINT_SINK_TYPE_NAME, PRINT_SINK_TYPE_ID, FfiTypeInformation::new(None))?;
        return Ok(client.register_ffi_handler(
            PRINT_CUSTOM_CALL_TARGET,
            platform_name,
            FfiHandler::from(handle_print_for_host as XLA_FFI_Handler),
            FfiHandlerTraits::NONE,
        )?);
    }

    #[cfg(any(feature = "cuda-12", feature = "cuda-13"))]
    if platform_name.eq_ignore_ascii_case("cuda") {
        client.register_ffi_type(PRINT_SINK_TYPE_NAME, PRINT_SINK_TYPE_ID, FfiTypeInformation::new(None))?;
        return Ok(client.register_ffi_handler(
            PRINT_CUSTOM_CALL_TARGET,
            platform_name,
            FfiHandler::from(handle_print_for_cuda as XLA_FFI_Handler),
            FfiHandlerTraits::NONE,
        )?);
    }

    // TODO(eaplatanios): What about other platforms? This doesn't feel very extensible? Can we not make it applicable
    //  to all platforms whose PJRT plugins support the FFI extension?

    Err(PjrtError::unimplemented(format!(
        "the `{PRINT_CUSTOM_CALL_TARGET}` handler cannot read operand buffers of the `{platform_name}` platform",
    ))
    .into())
}

/// Returns the built-in print provider without loading a PJRT plugin. Its runtimes attach `sink` to the executions
/// that print, and with no sink those executions write to standard error.
#[inline]
pub(crate) fn print_runtime_provider(sink: Option<Arc<dyn PrintSink>>) -> Arc<dyn RuntimeProvider> {
    Arc::new(PrintRuntimeProvider { sink })
}

/// Returns the built-in ordered I/O transport provider without performing native initialization.
#[inline]
pub(crate) fn ordered_io_runtime_provider() -> Arc<dyn RuntimeProvider> {
    Arc::new(OrderedIoRuntimeProvider)
}

/// Built-in platform admission and registration for printing.
struct PrintRuntimeProvider {
    /// [`PrintSink`] of the runtimes that this provider initializes, or [`None`] for standard error.
    sink: Option<Arc<dyn PrintSink>>,
}

impl RuntimeProvider for PrintRuntimeProvider {
    fn identifier(&self) -> &str {
        PRINT_CUSTOM_CALL_TARGET
    }

    fn initialize(
        &self,
        client: &'static Client<'static>,
        requirement: &RuntimeRequirement,
    ) -> Result<Arc<dyn RuntimeExtension>, Error> {
        requirement.validate_builtin(self.identifier())?;
        ensure_print_handler_registered(client)?;
        Ok(Arc::new(PrintRuntime { sink: self.sink.clone() }))
    }
}

/// Print runtime of one session, which attaches the session's [`PrintSink`] to each execution that prints. Without a
/// sink, it attaches nothing, so those executions need no execution context and write to standard error.
struct PrintRuntime {
    /// [`PrintSink`] of the session, which the execution user data points to, or [`None`] for standard error.
    sink: Option<Arc<dyn PrintSink>>,
}

impl RuntimeExtension for PrintRuntime {
    fn prepare(&self, resources: &mut ExecutionResources) -> Result<(), Error> {
        let Some(sink) = &self.sink else {
            return Ok(());
        };

        let data = std::ptr::from_ref(sink).cast_mut().cast();

        // SAFETY: `data` points to an `Arc<dyn PrintSink>`, which is the type that the print handler reads under
        // `PRINT_SINK_TYPE_ID`, and the handler only reads it. The pointee is a field of this runtime, which the
        // session's runtime registry owns in a stable `Arc` allocation and keeps alive until the execution fence of
        // every invocation that carries the pointer completes, including invocations whose outputs the caller dropped.
        // `PrintSink` requires `Sync`, so the handlers of several devices may use the sink concurrently.
        unsafe { resources.add_ffi_user_data(FfiUserData::new(PRINT_SINK_TYPE_ID, data)) }
    }
}

/// Verified native ordered I/O token transport admission, independent of print registration.
struct OrderedIoRuntimeProvider;

impl RuntimeProvider for OrderedIoRuntimeProvider {
    fn identifier(&self) -> &str {
        ORDERED_IO_RUNTIME_IDENTIFIER
    }

    fn initialize(
        &self,
        client: &'static Client<'static>,
        requirement: &RuntimeRequirement,
    ) -> Result<Arc<dyn RuntimeExtension>, Error> {
        requirement.validate_builtin(self.identifier())?;
        let platform_name = client.platform_name()?;
        // TODO(eaplatanios): Why is this hardcoding specific platform names? Isn't this hurting portability?
        if !["cpu", "cuda"].iter().any(|platform| platform_name.eq_ignore_ascii_case(platform)) {
            return Err(ExecutionError::UnsupportedEffectPlatform { platform: platform_name.into_owned() }.into());
        }
        Ok(Arc::new(OrderedIoRuntime))
    }
}

/// Ordered I/O admission introduces no per invocation user data of its own.
struct OrderedIoRuntime;

impl RuntimeExtension for OrderedIoRuntime {}

/// Memory location of the value buffer passed to one print callback.
#[derive(Copy, Clone)]
enum PrintBufferMemory {
    /// CPU buffer that the callback can read directly.
    Host,

    // TODO(eaplatanios): Why is this hardcoding a specific platform name? Can we generalize it to `Ffi(FfiStream)`?
    /// CUDA device buffer read back through the invocation's stream.
    #[cfg(any(feature = "cuda-12", feature = "cuda-13"))]
    Cuda(FfiStream),
}

/// XLA FFI handler for [`PRINT_CUSTOM_CALL_TARGET`] custom calls whose operands live in host memory. Refer to the
/// documentation of [`PRINT_CUSTOM_CALL_TARGET`] for the calling convention that this handler decodes.
unsafe extern "C" fn handle_print_for_host(call_frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
    // SAFETY: XLA passes a call frame that it owns and keeps valid for the duration of this invocation.
    unsafe { handle_print_for_memory(call_frame, |_| Ok(PrintBufferMemory::Host)) }
}

// TODO(eaplatanios): Why is this hardcoding a specific platform name? Can we generalize it to `handle_print_for_ffi`?
/// XLA FFI handler for [`PRINT_CUSTOM_CALL_TARGET`] custom calls whose operands live in CUDA device memory.
#[cfg(any(feature = "cuda-12", feature = "cuda-13"))]
unsafe extern "C" fn handle_print_for_cuda(call_frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
    // SAFETY: XLA passes a call frame that it owns and keeps valid for the duration of this invocation, and the
    // stream that the call frame context returns stays valid for the same duration.
    unsafe {
        handle_print_for_memory(call_frame, |call_frame| Ok(PrintBufferMemory::Cuda(call_frame.context()?.stream()?)))
    }
}

/// Decodes one XLA FFI invocation and prints it using the memory location returned by `memory`. Failures are returned
/// to XLA as FFI errors, and the effect callback guard is held for the whole invocation.
///
/// # Safety
///
/// `call_frame` must be the call frame that XLA passed to the invoking handler, and it must remain valid until this
/// function returns. Its buffers must reside in the memory location that `memory` reports.
unsafe fn handle_print_for_memory(
    call_frame: *mut XLA_FFI_CallFrame,
    memory: impl FnOnce(&FfiCallFrame<'_>) -> Result<PrintBufferMemory, FfiError>,
) -> *mut XLA_FFI_Error {
    // SAFETY: The XLA runtime passes a call frame that is valid for the duration of this invocation, and all
    // further unsafe access to it is localized in the safe `FfiCallFrame` wrapper and `handle_print_call_frame`.
    let _callback_guard = EffectCallbackGuard::enter();
    unsafe {
        match FfiCallFrame::from_c_api(call_frame) {
            Err(_) => std::ptr::null_mut(),
            Ok(call_frame) if call_frame.register_metadata(FfiTypeId::default()) => std::ptr::null_mut(),
            Ok(call_frame) if call_frame.stage() != FfiExecutionStage::Execution => std::ptr::null_mut(),
            Ok(call_frame) => match call_frame.api() {
                Err(_) => std::ptr::null_mut(),
                Ok(api) => match memory(&call_frame).and_then(|memory| handle_print_call_frame(&call_frame, memory)) {
                    Ok(()) => std::ptr::null_mut(),
                    Err(error) => error.to_c_api(api),
                },
            },
        }
    }
}

/// Decodes a [`PRINT_CUSTOM_CALL_TARGET`] call frame and writes one `"<label>: <rendered value>"` line to the
/// [`PrintSink`] that the execution carries, or to standard error if it carries none.
fn handle_print_call_frame(call_frame: &FfiCallFrame<'_>, memory: PrintBufferMemory) -> Result<(), FfiError> {
    for output in call_frame.outputs() {
        let FfiOutput::Buffer { buffer } = output?;
        if buffer.element_type() != FfiBufferType::Token {
            return Err(FfiError::invalid_argument(format!(
                "expected the `{PRINT_CUSTOM_CALL_TARGET}` custom call to have only token results",
            )));
        }
    }

    let (label, data_type) = decode_print_attributes(call_frame)?;
    let mut value = None;
    for input in call_frame.inputs() {
        let FfiInput::Buffer { buffer } = input?;
        if buffer.element_type() != FfiBufferType::Token {
            value = Some(buffer);
            break;
        }
    }

    let Some(value) = value else {
        return Err(FfiError::invalid_argument(format!(
            "expected the `{PRINT_CUSTOM_CALL_TARGET}` custom call to have one non-token input buffer",
        )));
    };

    let line = format_print_buffer(label, data_type, &value, memory)?;

    // An execution of a session without a sink, or one that PJRT runs directly, carries no sink, which is not an
    // error. It may have no execution context at all, in which case looking up user data would crash, or a context
    // without user data of the sink type.
    let sink = match call_frame.context() {
        Ok(context)
            if context
                .custom_options()
                .is_ok_and(|options| options.contains_key(EXECUTION_CONTEXT_OPTION) == Ok(true)) =>
        {
            context.user_data(PRINT_SINK_TYPE_ID).map_or(std::ptr::null_mut(), |user_data| user_data.data)
        }
        _ => std::ptr::null_mut(),
    };

    if sink.is_null() {
        eprintln!("{line}");
        return Ok(());
    }

    // SAFETY: User data of this type always points to an `Arc<dyn PrintSink>`, which its producer (e.g., the print
    // runtime of the executing session) keeps alive until the execution completes. Executions that carry no context
    // never reach this point, because they lack the option that marks an execution context.
    let sink = unsafe { &*sink.cast::<Arc<dyn PrintSink>>() };

    // A panic of the sink must not unwind into XLA, so it fails this print instead. Dropping a panic payload that is
    // not a string could panic again, so such a payload is leaked.
    match catch_unwind(AssertUnwindSafe(|| sink.write_line(&line))) {
        Ok(()) => Ok(()),
        Err(payload) => {
            let message = match payload.downcast::<String>() {
                Ok(message) => *message,
                Err(payload) => match payload.downcast_ref::<&str>() {
                    Some(message) => (*message).to_owned(),
                    None => {
                        std::mem::forget(payload);
                        "the panic payload is not a string".to_owned()
                    }
                },
            };
            Err(FfiError::internal(format!("the print sink panicked: {message}")))
        }
    }
}

/// Decodes the print label and the optional data type of the printed value from a print call frame.
fn decode_print_attributes<'o>(call_frame: &FfiCallFrame<'o>) -> Result<(&'o str, Option<DataType>), FfiError> {
    let mut label = None;
    let mut data_type = None;
    for attribute in call_frame.attributes() {
        let (name, attribute) = attribute?;
        if !matches!(name, PRINT_LABEL_ATTRIBUTE | PRINT_DATA_TYPE_ATTRIBUTE) {
            continue;
        }

        let FfiAttribute::String { string } = attribute else {
            return Err(FfiError::invalid_argument(format!(
                "expected the `{name}` attribute of the `{PRINT_CUSTOM_CALL_TARGET}` custom call to be a string",
            )));
        };

        if name == PRINT_LABEL_ATTRIBUTE {
            label = Some(string);
        } else {
            data_type = Some(match string {
                "zero" => DataType::Zero,
                "f4e2m1fn" => DataType::F4E2M1FN,
                "f6e2m3fn" => DataType::F6E2M3FN,
                "f6e3m2fn" => DataType::F6E3M2FN,
                _ => {
                    return Err(FfiError::invalid_argument(format!(
                        "unsupported data type `{string}` for the `{PRINT_CUSTOM_CALL_TARGET}` custom call",
                    )));
                }
            });
        }
    }

    let label = label.ok_or_else(|| {
        FfiError::invalid_argument(format!(
            "missing required `{PRINT_LABEL_ATTRIBUTE}` string attribute in the `{PRINT_CUSTOM_CALL_TARGET}` \
             custom call",
        ))
    })?;

    Ok((label, data_type))
}

/// Formats a dense row-major print buffer using the core array formatter, as values of `data_type` when one is
/// provided and as values of the element type of the buffer otherwise.
fn format_print_buffer(
    label: &str,
    data_type: Option<DataType>,
    buffer: &FfiBuffer<'_>,
    memory: PrintBufferMemory,
) -> Result<String, FfiError> {
    /// Formats the sub-byte floats that the Foreign Function Interface (FFI) carries as `f32`. Converting each element
    /// as it is written preserves the rounding and scalar spelling of the data type without allocating a second array.
    fn format_floats<T: ArrayElement + Display>(
        label: &str,
        addressing: &ArrayAddressing,
        bytes: &[u8],
    ) -> Result<String, FfiError> {
        let mut line = format!("{label}: ");
        addressing
            .fmt_elements(&mut line, |line, index| -> Result<(), Box<dyn std::error::Error>> {
                let value = f32::decode(&bytes[addressing.byte_range_for_flat_index(index)]).convert_to::<T>()?;
                write!(line, "{value}")?;
                Ok(())
            })
            .map_err(|error| FfiError::invalid_argument(error.to_string()))?;
        Ok(line)
    }

    let invalid_storage = |error: ProgramError| FfiError::invalid_argument(error.to_string());
    let (addressing, bytes) = read_print_buffer(buffer, memory)?;
    match (data_type, buffer.element_type()) {
        (None, _) => {
            let value = addressing.display_storage(&bytes).map_err(invalid_storage)?;
            Ok(format!("{label}: {value}"))
        }
        (Some(DataType::Zero), FfiBufferType::Predicate) => {
            addressing.validate_storage_bytes(&bytes).map_err(invalid_storage)?;
            let logical = ArrayAddressing::new(addressing.r#type().clone().with_data_type(DataType::Zero))
                .map_err(invalid_storage)?;
            let value = logical.display_storage(&[]).map_err(invalid_storage)?;
            Ok(format!("{label}: {value}"))
        }
        (Some(DataType::F4E2M1FN), FfiBufferType::F32) => format_floats::<f4e2m1fn>(label, &addressing, &bytes),
        (Some(DataType::F6E2M3FN), FfiBufferType::F32) => format_floats::<f6e2m3fn>(label, &addressing, &bytes),
        (Some(DataType::F6E3M2FN), FfiBufferType::F32) => format_floats::<f6e3m2fn>(label, &addressing, &bytes),
        (Some(data_type), carrier) => Err(FfiError::invalid_argument(format!(
            "invalid `{PRINT_CUSTOM_CALL_TARGET}` buffer type `{carrier}` for data type `{data_type}`",
        ))),
    }
}

/// Borrows the dense CPU buffer for the callback or reads the device buffer through its CUDA stream.
fn read_print_buffer<'a>(
    buffer: &'a FfiBuffer<'_>,
    memory: PrintBufferMemory,
) -> Result<(ArrayAddressing, Cow<'a, [u8]>), FfiError> {
    let data_type = DataType::from_pjrt(BufferType::from_proto(buffer.element_type().proto()))
        .map_err(|error| FfiError::invalid_argument(error.to_string()))?;
    if data_type.is_token() || !data_type.bit_width().is_multiple_of(8) {
        return Err(FfiError::invalid_argument(format!(
            "the `{PRINT_CUSTOM_CALL_TARGET}` custom call requires a byte-aligned value buffer, got `{data_type}`",
        )));
    }

    let dimensions = buffer
        .dimensions()
        .iter()
        .map(|&dimension| {
            usize::try_from(dimension).map_err(|_| {
                FfiError::invalid_argument(format!("invalid `{PRINT_CUSTOM_CALL_TARGET}` buffer dimension {dimension}"))
            })
        })
        .collect::<Result<Vec<_>, _>>()?;

    let array_type = ArrayType::new_static(data_type, dimensions);
    let addressing = ArrayAddressing::new(array_type).map_err(|error| FfiError::invalid_argument(error.to_string()))?;
    let byte_count = addressing.storage_byte_len();
    if byte_count > isize::MAX as usize {
        return Err(FfiError::invalid_argument(format!(
            "`{PRINT_CUSTOM_CALL_TARGET}` buffer exceeds the maximum slice length",
        )));
    }

    // An empty buffer may have a null data pointer.
    if byte_count == 0 {
        return Ok((addressing, Cow::Borrowed(&[])));
    }

    // SAFETY: XLA keeps the buffer allocation alive for the entire callback invocation.
    let data = unsafe { buffer.data() };
    if data.is_null() {
        return Err(FfiError::internal(format!(
            "encountered null data pointer for a non-empty `{PRINT_CUSTOM_CALL_TARGET}` input buffer",
        )));
    }

    let bytes = match memory {
        PrintBufferMemory::Host => {
            // SAFETY: XLA keeps this host input readable for the callback, and nothing writes to it meanwhile, because
            // the handler rejects every result other than a token before it reads its inputs, so no result buffer can
            // alias this one. Its dense byte-aligned layout and checked shape bound the slice to the allocation and
            // the maximum slice length.
            Cow::Borrowed(unsafe { std::slice::from_raw_parts(data.cast::<u8>(), byte_count) })
        }
        #[cfg(any(feature = "cuda-12", feature = "cuda-13"))]
        PrintBufferMemory::Cuda(stream) => {
            let mut bytes = vec![0u8; byte_count];
            // SAFETY: The device allocation and the host destination each hold at least `byte_count` bytes,
            // and the stream is the stream of this invocation.
            unsafe { copy_cuda_bytes(data, bytes.as_mut_ptr().cast(), byte_count, stream) }?;
            Cow::Owned(bytes)
        }
    };

    Ok((addressing, bytes))
}

// TODO(eaplatanios): Review from here onwards.

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use indoc::indoc;
    use pretty_assertions::assert_eq;
    use ryft_core::{
        AddOperation, BatchAxis, Device, DeviceMesh, Dimension, DomainTracer, Layout, LogicalMesh, MeshAxis,
        MeshAxisType, Placeholder, Print, ProjectedValue, Shape, ShardMapOptions, Sharding, ShardingDimension,
        TiledLayout, Typed, batch, shard_map,
    };
    use ryft_pjrt::extensions::ffi::XLA_FFI_Buffer;
    #[cfg(feature = "cuda-13")]
    use ryft_pjrt::{ClientOptions, GpuClientOptions, GpuMemoryAllocator, GpuPlatform};
    use ryft_pjrt::{ExecutionContext, ExecutionDeviceInputs, ExecutionInput, NamedValue, Program};

    #[cfg(feature = "cuda-13")]
    use crate::Platform;
    use crate::lowering::tests::{ProgramBuilder, shard_map_module, test_sharding, unproject_plain_program};
    use crate::sessions::runtimes::RuntimeRegistry;
    use crate::sessions::tests::{domain_mesh, f64_vector, read_first_shard};
    use crate::tests::{
        PrintCaptureExecution, cpu_client, execution_client, replicated_array, session_with_print_capture,
        test_compilation_options, values_from_bytes, values_to_bytes,
    };
    use crate::{
        Array, ArrayConstant, ArrayTracer, CompiledFunction, Options, ProgramLoweringExtension, ProgramLoweringOptions,
        RuntimeError, RuntimeExtensions, Session, compile, stage,
    };

    use super::*;

    /// Eagerly binds one `print` on `client` and verifies that the handler fires once with the device value and that
    /// the payload passes through unchanged.
    fn assert_eager_bind_executes_print_effect(client: &'static Client<'static>) -> Result<(), Error> {
        let mesh = domain_mesh(client, "x", 1);
        let (session, prints) = session_with_print_capture(client)?;
        let values = [1.5f32, 2.5, 3.5, 4.5, 5.5, 6.5];
        let r#type = ArrayType::new_static(DataType::F32, [2, 3])
            .with_layout(Layout::Tiled(TiledLayout::new(vec![0, 1], Vec::new())));
        let input = Array::from_host_buffer(&session, r#type, mesh, None, values_to_bytes(&values))?;
        let input_type = input.r#type().into_owned();

        // Eager dispatch registers the callback and prints the matrix in logical order despite its storage layout.
        let output = input.print("x")?;
        session.synchronize()?;

        assert_eq!(prints.take_lines(), vec!["x: [[1.5, 2.5, 3.5], [4.5, 5.5, 6.5]]"]);
        assert_eq!(output.r#type().as_ref(), &input_type);
        assert_eq!(output.copy_to_host()?.elements::<f32>()?, values);
        Ok(())
    }

    /// Compiles the StableHLO `module`, whose `@main` function takes one `tensor<2xf64>` argument, after replacing each
    /// `__TARGET__` with [`PRINT_CUSTOM_CALL_TARGET`]. It then executes it directly through PJRT with `context` and
    /// `custom_options` on `[1.5, 2.5]` and returns the `f64` elements of each output.
    fn execute_print_module(
        client: &'static Client<'static>,
        module: &str,
        context: Option<ExecutionContext>,
        custom_options: &[NamedValue],
    ) -> Result<Vec<Vec<f64>>, Error> {
        ensure_print_handler_registered(client)?;
        let program = Program::Mlir { bytecode: module.replace("__TARGET__", PRINT_CUSTOM_CALL_TARGET).into_bytes() };
        let executable = client.compile(&program, &test_compilation_options(client, None))?;
        let device = executable.addressable_devices()?.remove(0);
        let input_bytes = values_to_bytes(&[1.5f64, 2.5]);
        let input = client.buffer(input_bytes.as_slice(), BufferType::F64, [2], None, device, None)?;
        let inputs = [ExecutionInput { buffer: Arc::new(input), donatable: false }];
        let inputs = ExecutionDeviceInputs { inputs: &inputs, ..Default::default() };
        let execution = executable.execute(vec![inputs], Vec::new(), 0, context, None, None, None, custom_options)?;
        let outputs = execution.block_until_ready()?.remove(0).outputs;
        outputs
            .iter()
            .map(|output| Ok(values_from_bytes::<f64>(output.copy_to_host(None)?.r#await()?.as_slice())))
            .collect()
    }

    /// Returns an XLA FFI buffer descriptor of `r#type` and `dimensions` over `bytes`.
    fn ffi_buffer(r#type: FfiBufferType, bytes: &[u8], dimensions: &[i64]) -> XLA_FFI_Buffer {
        XLA_FFI_Buffer {
            struct_size: size_of::<XLA_FFI_Buffer>(),
            extension_start: std::ptr::null_mut(),
            data_type: unsafe { r#type.to_c_api() },
            data: bytes.as_ptr().cast_mut().cast(),
            rank: dimensions.len() as i64,
            dimensions: dimensions.as_ptr(),
        }
    }

    #[test]
    fn test_print_sink_write_line() {
        // Closures are sinks, which is how a sink is shared, and a sink receives each line as it is written.
        let capture = PrintCapture::new();
        let shared = capture.clone();
        let sink = move |line: &str| shared.write_line(line);
        sink.write_line("x: 3.5");
        sink.write_line("y: [1.5, 2.5]");
        assert_eq!(capture.lines(), vec!["x: 3.5", "y: [1.5, 2.5]"]);
    }

    #[test]
    fn test_print_capture_new() {
        // A new capture is empty, and its clones share its buffer.
        let capture = PrintCapture::new();
        let clone = capture.clone();
        assert_eq!(capture.lines(), Vec::<String>::new());
        clone.write_line("x: 3.5");
        assert_eq!(capture.lines(), vec!["x: 3.5"]);
    }

    #[test]
    fn test_print_capture_lines() {
        let capture = PrintCapture::new();
        capture.write_line("x: 3.5");
        capture.write_line("y: [1.5, 2.5]");

        // Reading the lines leaves them in the capture.
        assert_eq!(capture.lines(), vec!["x: 3.5", "y: [1.5, 2.5]"]);
        assert_eq!(capture.lines(), vec!["x: 3.5", "y: [1.5, 2.5]"]);
    }

    #[test]
    fn test_print_capture_take_lines() {
        let capture = PrintCapture::new();
        capture.write_line("x: 3.5");
        capture.write_line("y: [1.5, 2.5]");

        // Taking the lines empties the capture for the lines that arrive later.
        assert_eq!(capture.take_lines(), vec!["x: 3.5", "y: [1.5, 2.5]"]);
        assert_eq!(capture.take_lines(), Vec::<String>::new());
        capture.write_line("z: 4.5");
        assert_eq!(capture.take_lines(), vec!["z: 4.5"]);
    }

    #[test]
    fn test_print_capture_debug() {
        let capture = PrintCapture::new();
        assert_eq!(format!("{capture:?}"), "PrintCapture { lines: [] }");
        capture.write_line("x: 3.5");
        assert_eq!(format!("{capture:?}"), r#"PrintCapture { lines: ["x: 3.5"] }"#);
    }

    #[test]
    fn test_ensure_print_handler_registered() -> Result<(), Error> {
        let client = cpu_client(1);
        ensure_print_handler_registered(client)?;
        // Registration is idempotent.
        ensure_print_handler_registered(client)?;

        // The program threads one token chain through three prints of an `f64` vector argument, an `f64` scalar
        // constant, and an `f32` vector constant.
        let prints = PrintCapture::new();
        let capture = PrintCaptureExecution::new(client, &prints)?;
        let outputs = execute_print_module(
            client,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<2xf64>) -> tensor<2xf64> {
                    %scalar = stablehlo.constant dense<3.5> : tensor<f64>
                    %floats = stablehlo.constant dense<[1.0, 2.0]> : tensor<2xf32>
                    %token0 = stablehlo.create_token : !stablehlo.token
                    %token1 = stablehlo.custom_call @"__TARGET__"(%arg0, %token0)
                      {api_version = 4 : i32, backend_config = {label = "x"}, has_side_effect = true}
                      : (tensor<2xf64>, !stablehlo.token) -> !stablehlo.token
                    %token2 = stablehlo.custom_call @"__TARGET__"(%scalar, %token1)
                      {api_version = 4 : i32, backend_config = {label = "scalar"}, has_side_effect = true}
                      : (tensor<f64>, !stablehlo.token) -> !stablehlo.token
                    %token3 = stablehlo.custom_call @"__TARGET__"(%floats, %token2)
                      {api_version = 4 : i32, backend_config = {label = "floats"}, has_side_effect = true}
                      : (tensor<2xf32>, !stablehlo.token) -> !stablehlo.token
                    return %arg0 : tensor<2xf64>
                  }
                }
            "#},
            Some(capture.context()?),
            capture.options(),
        );
        assert_eq!(outputs?, vec![vec![1.5, 2.5]]);
        assert_eq!(prints.take_lines(), vec!["x: [1.5, 2.5]", "scalar: 3.5", "floats: [1.0, 2.0]"]);
        Ok(())
    }

    #[test]
    fn test_print_runtime_provider() -> Result<(), Error> {
        let client = cpu_client(1);
        let provider = print_runtime_provider(None);
        let requirement = RuntimeRequirement::builtin(PRINT_CUSTOM_CALL_TARGET);

        // Repeated initialization registers the same handler again, which XLA accepts.
        provider.initialize(client, &requirement)?;
        provider.initialize(client, &requirement)?;

        let requirement = RuntimeRequirement::new(PRINT_CUSTOM_CALL_TARGET, 2)?;
        assert!(matches!(
            provider.initialize(client, &requirement),
            Err(Error::Runtime(RuntimeError::UnsupportedVersion { identifier, version: 2 }))
                if identifier == PRINT_CUSTOM_CALL_TARGET,
        ));
        Ok(())
    }

    #[test]
    fn test_print_runtime_prepare() -> Result<(), Error> {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let requirements = [RuntimeRequirement::builtin(PRINT_CUSTOM_CALL_TARGET)];

        // The default sink attaches nothing, so an execution that prints needs no execution context.
        let extensions = RuntimeExtensions::empty().with_provider(print_runtime_provider(None))?;
        let registry = RuntimeRegistry::new(client, extensions);
        let (context, options, retained) = registry.prepare(&requirements, &mesh)?.into_parts();
        assert!(context.is_none());
        assert_eq!(options, Vec::new());
        assert!(retained.is_none());

        // A sink is attached through an execution context, which the registry then tracks until execution completes.
        let sink: Arc<dyn PrintSink> = Arc::new(PrintCapture::new());
        let extensions = RuntimeExtensions::empty().with_provider(print_runtime_provider(Some(sink)))?;
        let registry = RuntimeRegistry::new(client, extensions);
        let (context, options, retained) = registry.prepare(&requirements, &mesh)?.into_parts();
        assert!(context.is_some());
        assert_eq!(options, vec![NamedValue::new(EXECUTION_CONTEXT_OPTION, true)]);
        assert_eq!(retained.map(|retained| retained.len()), Some(0));
        Ok(())
    }

    #[test]
    fn test_ordered_io_runtime_provider() -> Result<(), Error> {
        let client = cpu_client(1);
        let provider = ordered_io_runtime_provider();
        provider.initialize(client, &RuntimeRequirement::builtin(ORDERED_IO_RUNTIME_IDENTIFIER))?;

        let requirement = RuntimeRequirement::new(ORDERED_IO_RUNTIME_IDENTIFIER, 2)?;
        assert!(matches!(
            provider.initialize(client, &requirement),
            Err(Error::Runtime(RuntimeError::UnsupportedVersion { identifier, version: 2 }))
                if identifier == ORDERED_IO_RUNTIME_IDENTIFIER,
        ));
        Ok(())
    }

    #[test]
    fn test_print_operation_lower() -> Result<(), Error> {
        // In a flat program with two prints, the token chain is created lazily by one zero-operand
        // `stablehlo.after_all` at the first print, the second print consumes the first print's token result, and
        // each print's data flow output is its forwarded input. The final add therefore reads `%arg0` and `%0`
        // rather than custom call results.
        let array_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(2)]));
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(array_type.clone());
        let doubled = builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, input], None)?[0];
        let first =
            builder.add_instruction(PrintOperation::<ArrayType>::new("first"), Vec::new(), vec![input], None)?[0];
        let second =
            builder.add_instruction(PrintOperation::<ArrayType>::new("second"), Vec::new(), vec![doubled], None)?[0];
        let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![first, second], None)?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder],
            vec![Placeholder],
        )?;
        let program = unproject_plain_program(program);
        let input_types = vec![array_type.clone()];
        let output_types = vec![array_type];
        let module = program.to_rendered_mlir(
            "main",
            &ProgramLoweringOptions::new()
                .without_pruning()
                .with_input_types(&input_types)
                .with_output_types(&output_types),
        )?;

        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<2xf64>) -> tensor<2xf64> {
                    %0 = stablehlo.add %arg0, %arg0 : tensor<2xf64>
                    %1 = stablehlo.after_all  : !stablehlo.token
                    %2 = stablehlo.custom_call @ryft.print(%arg0, %1) {api_version = 4 : i32, backend_config = {label = "first"}, has_side_effect = true, operand_layouts = [dense<0> : tensor<1xindex>, dense<> : tensor<0xindex>], result_layouts = [dense<> : tensor<0xindex>]} : (tensor<2xf64>, !stablehlo.token) -> !stablehlo.token
                    %3 = stablehlo.custom_call @ryft.print(%0, %2) {api_version = 4 : i32, backend_config = {label = "second"}, has_side_effect = true, operand_layouts = [dense<0> : tensor<1xindex>, dense<> : tensor<0xindex>], result_layouts = [dense<> : tensor<0xindex>]} : (tensor<2xf64>, !stablehlo.token) -> !stablehlo.token
                    %4 = stablehlo.add %arg0, %0 : tensor<2xf64>
                    return %4 : tensor<2xf64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_print_operation_lower_executable_effect_boundary() -> Result<(), Error> {
        for effect_class in [EffectClass::UnorderedIo, EffectClass::OrderedIo, EffectClass::DeviceOrderedIo] {
            let ordered = effect_class.is_ordered();
            let array_type = ArrayType::scalar(DataType::F32);
            let mut builder = ProgramBuilder::new();
            let input = builder.add_input(array_type.clone());
            builder.add_instruction(
                PrintOperation::<ArrayType>::new("value").with_effect_class(effect_class),
                Vec::new(),
                vec![input],
                None,
            )?;
            let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(vec![], vec![Placeholder], vec![])?;
            let lowered = (unproject_plain_program(program)).to_mlir(
                "main",
                &ProgramLoweringOptions::new()
                    .without_pruning()
                    .with_input_types(&vec![array_type])
                    .with_output_types(&Vec::<ArrayType>::new())
                    .without_boundary_shardings()
                    .with_target_platform(Some("cpu"))
                    .with_reference_bindings(Vec::new(), Vec::new(), Vec::new()),
            )?;
            let (stable_hlo, boundary_mapping, runtime_requirements) = lowered.into_parts();
            assert_eq!(boundary_mapping.has_ordered_io(), ordered);
            let requirements = if ordered {
                vec![
                    RuntimeRequirement::builtin(ORDERED_IO_RUNTIME_IDENTIFIER),
                    RuntimeRequirement::builtin(PRINT_CUSTOM_CALL_TARGET),
                ]
            } else {
                vec![RuntimeRequirement::builtin(PRINT_CUSTOM_CALL_TARGET)]
            };
            assert_eq!(runtime_requirements.as_ref(), requirements);
            assert_eq!(boundary_mapping.has_device_ordered_io(), effect_class == EffectClass::DeviceOrderedIo);
            assert_eq!(boundary_mapping.has_unordered_io(), !ordered);
            assert!(boundary_mapping.has_effects());
            assert!(!boundary_mapping.requires_assertion_handler());
            assert_eq!(boundary_mapping.ordered_io_input_index(), ordered.then_some(1));
            assert_eq!(boundary_mapping.ordered_io_output_index(), ordered.then_some(0));
            assert_eq!(boundary_mapping.executable_input_count(), 1 + usize::from(ordered));
            let expected = if ordered {
                indoc! {"
                    module {
                      func.func @main(%arg0: tensor<f32>, %arg1: !stablehlo.token) -> !stablehlo.token {
                        %0 = stablehlo.custom_call @ryft.print(%arg0, %arg1) {api_version = 4 : i32, backend_config = \
                            {label = \"value\"}, has_side_effect = true, operand_layouts = [dense<> : tensor<0xindex>, \
                            dense<> : tensor<0xindex>], result_layouts = [dense<> : tensor<0xindex>]} : \
                            (tensor<f32>, !stablehlo.token) -> !stablehlo.token
                        return %0 : !stablehlo.token
                      }
                    }
                "}
            } else {
                indoc! {"
                    module {
                      func.func @main(%arg0: tensor<f32>) {
                        %0 = stablehlo.after_all  : !stablehlo.token
                        %1 = stablehlo.custom_call @ryft.print(%arg0, %0) {api_version = 4 : i32, backend_config = \
                            {label = \"value\"}, has_side_effect = true, operand_layouts = [dense<> : tensor<0xindex>, \
                            dense<> : tensor<0xindex>], result_layouts = [dense<> : tensor<0xindex>]} : \
                            (tensor<f32>, !stablehlo.token) -> !stablehlo.token
                        return
                      }
                    }
                "}
            };
            assert_eq!(stable_hlo, expected);
        }
        Ok(())
    }

    #[test]
    fn test_print_operation_lower_executes_in_order_on_cpu() -> Result<(), Error> {
        let client = cpu_client(1);
        ensure_print_handler_registered(client)?;
        let device = Device::from_pjrt(&client.addressable_devices()?[0])?;
        let mesh = DeviceMesh::new(LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Auto)?])?, vec![device])?;
        let (session, prints) = session_with_print_capture(client)?;

        let input_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(2)]))
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))?;
        // The traced closure cannot return errors, so a failed print panics the test.
        let compiled: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| {
                let x = x.print("x").unwrap();
                (x.clone() + x).print("doubled").unwrap()
            },
            input_type.clone(),
            &session,
            Options::new(mesh.clone()),
        )?;

        let values = [1.5f64, 2.5];
        let source = Array::from_host_buffer(&session, input_type, mesh, None, values_to_bytes(&values).as_slice())?;
        let output = compiled.executable().execute(&session, source)?;
        session.synchronize()?;

        // Both prints fire in program order, and the printed values are the forwarded inputs. The compiled function
        // still computes its data flow output, because each print is the identity on its input.
        assert_eq!(prints.take_lines(), vec!["x: [1.5, 2.5]".to_string(), "doubled: [3.0, 5.0]".to_string()]);
        assert_eq!(read_first_shard::<f64>(client, &output), vec![3.0, 5.0]);
        Ok(())
    }

    #[test]
    fn test_print_operation_lower_executes_in_order_on_multiple_devices() -> Result<(), Error> {
        let client = cpu_client(2);
        ensure_print_handler_registered(client)?;
        let mesh = domain_mesh(client, "x", 2);
        let (session, prints) = session_with_print_capture(client)?;
        let input_type = ArrayType::new_static(DataType::F64, [2])
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))?;
        // The traced closure cannot return errors, so a failed print panics the test.
        let compiled: CompiledFunction<ArrayType, ArrayType> = compile(
            |x| {
                let x = x.print("x").unwrap();
                (x.clone() + x).print("doubled").unwrap()
            },
            input_type.clone(),
            &session,
            Options::new(mesh.clone()),
        )?;

        let values = [1.5f64, 2.5];
        let source = Array::from_host_buffer(&session, input_type, mesh, None, values_to_bytes(&values).as_slice())?;
        let output = compiled.executable().execute(&session, source)?;
        session.synchronize()?;

        // Ordered prints outside of manual regions all run on the first device, so one order spans the devices.
        assert_eq!(prints.take_lines(), vec!["x: [1.5, 2.5]".to_string(), "doubled: [3.0, 5.0]".to_string()]);
        assert_eq!(output.copy_to_host()?.elements::<f64>()?, vec![3.0, 5.0]);
        Ok(())
    }

    #[test]
    fn test_print_operation_lower_executes_through_several_sessions() -> Result<(), Error> {
        // A program that one session compiled writes its lines to the sink of whichever session executes it.
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let (first, first_prints) = session_with_print_capture(client)?;
        let (second, second_prints) = session_with_print_capture(client)?;
        let input_type = f64_vector(&first, &mesh, &[1.5]).r#type().into_owned();
        // The staged closure cannot return errors, so a failed print panics the test.
        let staged = stage::<_, Vec<ArrayType>, Vec<ArrayType>>(
            |inputs| vec![inputs[0].clone().print("x").unwrap()],
            vec![input_type],
            Options::new(mesh.clone()),
        )?
        .into_inner();
        let lowered = first.lower_program(staged.source_program().program(), 0, &Options::new(mesh.clone()))?;
        let compiled = first.compile_program(&lowered)?;
        first.execute_program(&compiled, vec![f64_vector(&first, &mesh, &[1.5])])?;
        second.execute_program(&compiled, vec![f64_vector(&second, &mesh, &[2.5])])?;
        first.synchronize()?;
        second.synchronize()?;
        assert_eq!(first_prints.take_lines(), vec!["x: [1.5]"]);
        assert_eq!(second_prints.take_lines(), vec!["x: [2.5]"]);
        Ok(())
    }

    #[test]
    fn test_print_operation_lower_executes_once_on_multiple_devices() -> Result<(), Error> {
        let values = [1.5f64, 2.5, 3.5, 4.5];

        // A print outside of manual regions observes the whole logical value, so it runs once, on the first device of
        // the mesh, whether the devices hold copies of the value or shards of it.
        for axes in [vec![("x", 2)], vec![("x", 2), ("y", 2)]] {
            let client = cpu_client(axes.iter().map(|(_, size)| size).product());
            let logical_mesh = LogicalMesh::new(
                axes.iter()
                    .map(|(name, size)| MeshAxis::new(*name, *size, MeshAxisType::Auto))
                    .collect::<Result<Vec<_>, _>>()?,
            )?;
            let devices = client.addressable_devices()?.iter().map(Device::from_pjrt).collect::<Result<Vec<_>, _>>()?;
            let mesh = DeviceMesh::new(logical_mesh.clone(), devices)?;
            let (session, prints) = session_with_print_capture(client)?;
            let replicated = Sharding::replicated(logical_mesh.clone(), 1);
            let sharded =
                Sharding::new(logical_mesh, vec![ShardingDimension::sharded(axes.iter().map(|(name, _)| *name))])?;
            for sharding in [replicated, sharded] {
                for effect_class in [EffectClass::OrderedIo, EffectClass::DeviceOrderedIo, EffectClass::UnorderedIo] {
                    let input = Array::from_host_buffer(
                        &session,
                        ArrayType::new_static(DataType::F64, [4]),
                        mesh.clone(),
                        Some(sharding.clone()),
                        values_to_bytes(&values).as_slice(),
                    )?;
                    let output = input.print_with_effect_class("x", effect_class)?;
                    session.synchronize()?;
                    assert_eq!(prints.take_lines(), vec!["x: [1.5, 2.5, 3.5, 4.5]"], "{sharding} {effect_class}");
                    assert_eq!(output.copy_to_host()?.elements::<f64>()?, values, "{sharding} {effect_class}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_print_operation_lower_executes_once_per_shard_of_partially_manual_regions() -> Result<(), Error> {
        // The body of a map over `x` alone runs once for each shard along `x`, and each run spans the devices along
        // the auto axis `y`, so a print in the body runs once for each of the two shards, on their first devices.
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Manual)?,
            MeshAxis::new("y", 2, MeshAxisType::Auto)?,
        ])?;
        let sharding = test_sharding(&mesh, vec![ShardingDimension::sharded(["x"])], Vec::new());
        let client = cpu_client(4);
        for effect_class in [EffectClass::DeviceOrderedIo, EffectClass::UnorderedIo] {
            let module = shard_map_module::<_, ArrayType, ArrayType>(
                move |_, x: ArrayTracer| x.print_with_effect_class("shard", effect_class),
                ArrayType::new_static(DataType::F32, [4]),
                mesh.clone(),
                sharding.clone(),
                sharding.clone(),
                ShardMapOptions::new(),
            )?;
            let program = Program::Mlir { bytecode: module.into_bytes() };
            let executable = client.compile(&program, &test_compilation_options(client, Some(4)))?;
            let inputs = executable
                .addressable_devices()?
                .into_iter()
                .zip([[1.0f32, 2.0], [1.0, 2.0], [3.0, 4.0], [3.0, 4.0]])
                .map(|(device, values)| {
                    let bytes = values_to_bytes(&values);
                    let buffer = client.buffer(bytes.as_slice(), BufferType::F32, [2], None, device, None)?;
                    Ok(vec![ExecutionInput { buffer: Arc::new(buffer), donatable: false }])
                })
                .collect::<Result<Vec<_>, Error>>()?;
            let inputs = inputs.iter().map(|inputs| ExecutionDeviceInputs { inputs, ..Default::default() }).collect();
            let prints = PrintCapture::new();
            let capture = PrintCaptureExecution::new(client, &prints)?;
            let execution = executable.execute(
                inputs,
                Vec::new(),
                0,
                Some(capture.context()?),
                None,
                None,
                None,
                capture.options(),
            )?;
            let outputs = execution
                .block_until_ready()?
                .iter()
                .map(|output| Ok(values_from_bytes::<f32>(&output.outputs[0].copy_to_host(None)?.r#await()?)))
                .collect::<Result<Vec<_>, Error>>()?;

            // The shards along `x` run independently, so their lines have no order.
            let mut lines = prints.take_lines();
            lines.sort();
            assert_eq!(lines, vec!["shard: [1.0, 2.0]", "shard: [3.0, 4.0]"], "{effect_class}");
            assert_eq!(outputs, vec![vec![1.0, 2.0], vec![1.0, 2.0], vec![3.0, 4.0], vec![3.0, 4.0]], "{effect_class}");
        }
        Ok(())
    }

    #[test]
    fn test_print_operation_lower_executes_eagerly_in_shard_map() -> Result<(), Error> {
        // A print in the body of an eager map runs once for each shard, and its lines reach the session's sink.
        let client = cpu_client(2);
        let (session, prints) = session_with_print_capture(client)?;
        let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual)?])?;
        let devices = client.addressable_devices()?.iter().map(Device::from_pjrt).collect::<Result<Vec<_>, _>>()?;
        let mesh = DeviceMesh::new(logical_mesh.clone(), devices)?;
        let sharding = Sharding::new(logical_mesh.clone(), vec![ShardingDimension::sharded(["x"])])?;
        let r#type = ArrayType::new_static(DataType::F64, [4]).with_sharding(sharding.clone())?;
        let input = Array::from_host_buffer(&session, r#type, mesh, None, values_to_bytes(&[1.5f64, 2.5, 3.5, 4.5]))?;
        let output = shard_map(
            |local: ProjectedValue<ArrayType, DomainTracer<Session>>| {
                local.print_with_effect_class("shard", EffectClass::DeviceOrderedIo)
            },
            input,
            logical_mesh,
            sharding.clone(),
            sharding,
            ShardMapOptions::new(),
        )
        .map_err(ProgramError::from)?;
        session.synchronize()?;

        // The shards run independently, so their lines have no order.
        let mut lines = prints.take_lines();
        lines.sort();
        assert_eq!(lines, vec!["shard: [1.5, 2.5]", "shard: [3.5, 4.5]"]);
        assert_eq!(output.copy_to_host()?.elements::<f64>()?, vec![1.5, 2.5, 3.5, 4.5]);
        Ok(())
    }

    #[test]
    fn test_print_operation_lower_executes_eagerly() -> Result<(), Error> {
        assert_eager_bind_executes_print_effect(execution_client())
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    fn test_print_operation_lower_executes_eagerly_on_cuda() {
        let client = Platform::Cuda
            .client(Some(ClientOptions::GPU(GpuClientOptions {
                platform: Some(GpuPlatform::CUDA),
                allocator: GpuMemoryAllocator::CudaAsync { memory_fraction_to_preallocate: None },
                ..Default::default()
            })))
            .unwrap();
        assert_eager_bind_executes_print_effect(&client).unwrap();
    }

    #[test]
    fn test_print_operation_lower_preserves_sub_byte_and_zero_values() -> Result<(), Error> {
        let client = cpu_client(1);
        let (session, prints) = session_with_print_capture(client)?;
        let mesh = domain_mesh(client, "x", 1);
        for (data_type, bytes, expected) in [
            (DataType::I1, &[0, 1][..], "x: [0, -1]"),
            (DataType::I4, &[14, 3], "x: [-2, 3]"),
            (DataType::U2, &[2, 3], "x: [2, 3]"),
            (DataType::F4E2M1FN, &[0x02, 0x0a], "x: [1, -1]"),
            (DataType::F6E2M3FN, &[0x08, 0x28], "x: [1, -1]"),
            (DataType::F6E3M2FN, &[0x0c, 0x2c], "x: [1, -1]"),
            (DataType::Zero, &[], "x: [zero, zero]"),
        ] {
            let input = replicated_array(&session, &mesh, data_type, &[2], bytes);
            let output = input.print("x")?;
            session.synchronize()?;
            assert_eq!(prints.take_lines(), vec![expected], "{data_type}");
            assert_eq!(output.data_type(), data_type);
            assert_eq!(output.copy_to_host_bytes()?.as_slice(), bytes);
        }
        Ok(())
    }

    #[test]
    fn test_print_operation_lower_executes_batched_prints_on_cpu() -> Result<(), Error> {
        let client = cpu_client(1);
        ensure_print_handler_registered(client)?;
        let mesh = domain_mesh(client, "x", 1);
        let (session, prints) = session_with_print_capture(client)?;
        let session = session.with_device_mesh(mesh.clone());
        let input = f64_vector(&session, &mesh, &[1.5, 2.5]);

        // Eager batching binds one print of the whole batch through the `@ryft.print` host callback.
        let output = batch(|item| item.print("x"), input.clone(), BatchAxis::new(0), BatchAxis::new(0), None)?;
        session.synchronize()?;
        assert_eq!(prints.take_lines(), vec!["x: [1.5, 2.5]".to_string()]);
        assert_eq!(read_first_shard::<f64>(client, &output), vec![1.5, 2.5]);

        // Batching under a staging parent keeps the print in the staged program, which prints the whole batch once
        // per execution. The staged closure cannot return errors, so a failed batch panics the test.
        let staged = stage::<_, Vec<ArrayType>, Vec<ArrayType>>(
            |inputs| {
                let output =
                    batch(|item| item.print("x"), inputs[0].clone(), BatchAxis::new(0), BatchAxis::new(0), None);
                vec![output.unwrap()]
            },
            vec![input.r#type().into_owned()],
            Options::new(mesh.clone()),
        )?
        .into_inner();
        let lowered = session.lower_program(staged.source_program().program(), 0, &Options::new(mesh))?;
        assert!(lowered.stable_hlo().contains("@ryft.print"), "{}", lowered.stable_hlo());
        let compiled = session.compile_program(&lowered)?;
        let outputs = session.execute_program(&compiled, vec![input])?;
        session.synchronize()?;
        assert_eq!(prints.take_lines(), vec!["x: [1.5, 2.5]".to_string()]);
        assert_eq!(outputs.len(), 1);
        assert_eq!(read_first_shard::<f64>(client, &outputs[0]), vec![1.5, 2.5]);
        Ok(())
    }

    #[test]
    fn test_handle_print_call_frame() -> Result<(), Error> {
        let client = cpu_client(1);

        // A call without a value buffer has nothing to print.
        let prints = PrintCapture::new();
        let capture = PrintCaptureExecution::new(client, &prints)?;
        let outputs = execute_print_module(
            client,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<2xf64>) -> tensor<2xf64> {
                    %token0 = stablehlo.create_token : !stablehlo.token
                    %token1 = stablehlo.custom_call @"__TARGET__"(%token0)
                      {api_version = 4 : i32, backend_config = {label = "x"}, has_side_effect = true}
                      : (!stablehlo.token) -> !stablehlo.token
                    return %arg0 : tensor<2xf64>
                  }
                }
            "#},
            Some(capture.context()?),
            capture.options(),
        );
        assert!(matches!(
            outputs,
            Err(Error::Pjrt(PjrtError::InvalidArgument { message, .. }))
                if message == "expected the `ryft.print` custom call to have one non-token input buffer",
        ));
        assert_eq!(prints.take_lines(), Vec::<String>::new());

        // A data type that needs a carrier must arrive in that carrier.
        let prints = PrintCapture::new();
        let capture = PrintCaptureExecution::new(client, &prints)?;
        let outputs = execute_print_module(
            client,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<2xf64>) -> tensor<2xf64> {
                    %token0 = stablehlo.create_token : !stablehlo.token
                    %token1 = stablehlo.custom_call @"__TARGET__"(%arg0, %token0)
                      {api_version = 4 : i32, backend_config = {label = "x", data_type = "f4e2m1fn"}, has_side_effect = true}
                      : (tensor<2xf64>, !stablehlo.token) -> !stablehlo.token
                    return %arg0 : tensor<2xf64>
                  }
                }
            "#},
            Some(capture.context()?),
            capture.options(),
        );
        assert!(matches!(
            outputs,
            Err(Error::Pjrt(PjrtError::InvalidArgument { message, .. }))
                if message == "invalid `ryft.print` buffer type `f64` for data type `f4e2m1fn`",
        ));
        assert_eq!(prints.take_lines(), Vec::<String>::new());
        Ok(())
    }

    #[test]
    fn test_handle_print_call_frame_without_print_sink() -> Result<(), Error> {
        let client = cpu_client(1);
        let module = indoc! {r#"
            module {
              func.func @main(%arg0: tensor<2xf64>) -> tensor<2xf64> {
                %token0 = stablehlo.create_token : !stablehlo.token
                %token1 = stablehlo.custom_call @"__TARGET__"(%arg0, %token0)
                  {api_version = 4 : i32, backend_config = {label = "x"}, has_side_effect = true}
                  : (tensor<2xf64>, !stablehlo.token) -> !stablehlo.token
                return %arg0 : tensor<2xf64>
              }
            }
        "#};

        // An execution without an execution context, with one that the options do not mark, or with one that carries
        // no sink writes its line to standard error. The test harness does not capture standard error in a way that
        // this test could read, so it checks only that each execution succeeds with its outputs, and that the sink
        // of the unmarked context receives nothing.
        let prints = PrintCapture::new();
        let capture = PrintCaptureExecution::new(client, &prints)?;
        assert_eq!(execute_print_module(client, module, None, &[])?, vec![vec![1.5, 2.5]]);
        assert_eq!(execute_print_module(client, module, Some(capture.context()?), &[])?, vec![vec![1.5, 2.5]]);
        let context = Some(client.execution_context()?);
        assert_eq!(execute_print_module(client, module, context, capture.options())?, vec![vec![1.5, 2.5]]);
        assert_eq!(prints.take_lines(), Vec::<String>::new());
        Ok(())
    }

    #[test]
    fn test_handle_print_call_frame_with_panicking_print_sink() -> Result<(), Error> {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let panicking = Session::builder()
            .client(client)
            .print_sink(|line: &str| panic!("the sink rejected `{line}`"))
            .build()?;
        let (session, prints) = session_with_print_capture(client)?;

        // The panic fails the print instead of unwinding into XLA, and the session remains usable.
        assert!(matches!(
            f64_vector(&panicking, &mesh, &[1.5]).print("x"),
            Err(ProgramError::InvalidArgument { message, .. })
                if message == "the print sink panicked: the sink rejected `x: [1.5]`",
        ));
        panicking.synchronize()?;

        // A payload that is not a string has no message to report.
        let panicking = Session::builder().client(client).print_sink(|_: &str| std::panic::panic_any(42u32)).build()?;
        assert!(matches!(
            f64_vector(&panicking, &mesh, &[1.5]).print("x"),
            Err(ProgramError::InvalidArgument { message, .. })
                if message == "the print sink panicked: the panic payload is not a string",
        ));

        // Another session on the same client keeps printing to its own sink.
        f64_vector(&session, &mesh, &[2.5]).print("y")?;
        session.synchronize()?;
        assert_eq!(prints.take_lines(), vec!["y: [2.5]"]);
        Ok(())
    }

    #[test]
    fn test_handle_print_call_frame_with_reentrant_print_sink() -> Result<(), Error> {
        // A sink that owns its session keeps the session alive forever, so this sink holds the session only while the
        // test needs it. The locks ignore poisoning because nothing panics while holding them.
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let slot = Arc::new(Mutex::new(None::<Session>));
        let results = Arc::new(Mutex::new(Vec::new()));
        let sink = {
            let (slot, results) = (Arc::clone(&slot), Arc::clone(&results));
            move |_: &str| {
                if let Some(session) = slot.lock().unwrap_or_else(PoisonError::into_inner).as_ref() {
                    let result = session.synchronize().map_err(|error| error.to_string());
                    results.lock().unwrap_or_else(PoisonError::into_inner).push(result);
                }
            }
        };
        let session = Session::builder().client(client).print_sink(sink).build()?;
        *slot.lock().unwrap_or_else(PoisonError::into_inner) = Some(session.clone());

        // Synchronizing the session from inside its sink is rejected instead of waiting for the printing execution.
        f64_vector(&session, &mesh, &[1.5]).print("x")?;
        session.synchronize()?;
        let reentrant = ExecutionError::ReentrantDispatch.to_string();
        assert_eq!(*results.lock().unwrap_or_else(PoisonError::into_inner), vec![Err(reentrant.clone())]);

        // The session stays usable after the sink releases it.
        *slot.lock().unwrap_or_else(PoisonError::into_inner) = None;
        f64_vector(&session, &mesh, &[2.5]).print("x")?;
        session.synchronize()?;
        assert_eq!(*results.lock().unwrap_or_else(PoisonError::into_inner), vec![Err(reentrant)]);
        Ok(())
    }

    #[test]
    fn test_handle_print_call_frame_rejects_non_token_results_before_printing() {
        let client = cpu_client(1);
        let prints = PrintCapture::new();
        let capture = PrintCaptureExecution::new(client, &prints).unwrap();
        let outputs = execute_print_module(
            client,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<2xf64>) -> tensor<2xf64> {
                    %token0 = stablehlo.create_token : !stablehlo.token
                    %token1, %value = stablehlo.custom_call @"__TARGET__"(%arg0, %token0)
                      {api_version = 4 : i32, backend_config = {label = "x"}, has_side_effect = true}
                      : (tensor<2xf64>, !stablehlo.token) -> (!stablehlo.token, tensor<2xf64>)
                    return %value : tensor<2xf64>
                  }
                }
            "#},
            Some(capture.context().unwrap()),
            capture.options(),
        );
        assert!(matches!(
            outputs,
            Err(Error::Pjrt(PjrtError::InvalidArgument { message, .. }))
                if message == "expected the `ryft.print` custom call to have only token results",
        ));
        assert_eq!(prints.take_lines(), Vec::<String>::new());
    }

    #[test]
    fn test_decode_print_attributes() -> Result<(), Error> {
        let client = cpu_client(1);
        let module = |backend_config: &str| {
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<2xf64>) -> tensor<2xf64> {
                    %token0 = stablehlo.create_token : !stablehlo.token
                    %token1 = stablehlo.custom_call @"__TARGET__"(%arg0, %token0)
                      {api_version = 4 : i32, backend_config = __CONFIG__, has_side_effect = true}
                      : (tensor<2xf64>, !stablehlo.token) -> !stablehlo.token
                    return %arg0 : tensor<2xf64>
                  }
                }
            "#}
            .replace("__CONFIG__", backend_config)
        };

        // Unrelated attributes are ignored.
        let prints = PrintCapture::new();
        let capture = PrintCaptureExecution::new(client, &prints)?;
        let outputs = execute_print_module(
            client,
            &module("{label = \"x\", other = 1 : i32}"),
            Some(capture.context()?),
            capture.options(),
        );
        assert_eq!(outputs?, vec![vec![1.5, 2.5]]);
        assert_eq!(prints.take_lines(), vec!["x: [1.5, 2.5]"]);

        for (backend_config, expected) in [
            ("{}", "missing required `label` string attribute in the `ryft.print` custom call"),
            ("{label = 1 : i32}", "expected the `label` attribute of the `ryft.print` custom call to be a string"),
            ("{label = \"x\", data_type = \"f32\"}", "unsupported data type `f32` for the `ryft.print` custom call"),
        ] {
            let prints = PrintCapture::new();
            let capture = PrintCaptureExecution::new(client, &prints)?;
            let outputs =
                execute_print_module(client, &module(backend_config), Some(capture.context()?), capture.options());
            assert!(matches!(
                outputs,
                Err(Error::Pjrt(PjrtError::InvalidArgument { message, .. })) if message == expected,
            ));
            assert_eq!(prints.take_lines(), Vec::<String>::new());
        }
        Ok(())
    }

    #[test]
    fn test_format_print_buffer() -> Result<(), FfiError> {
        let dimensions = [2, 2];
        let integers = ffi_buffer(FfiBufferType::I8, &[255, 2, 3, 4], &dimensions);
        let integers = unsafe { FfiBuffer::from_c_api(&integers) }?;
        assert_eq!(format_print_buffer("x", None, &integers, PrintBufferMemory::Host)?, "x: [[-1, 2], [3, 4]]");

        let dimensions = [2];
        let predicates = ffi_buffer(FfiBufferType::Predicate, &[0, 1], &dimensions);
        let predicates = unsafe { FfiBuffer::from_c_api(&predicates) }?;
        assert_eq!(format_print_buffer("p", None, &predicates, PrintBufferMemory::Host)?, "p: [false, true]");

        // Hand-written FFI calls can contain f32 values that require rounding or saturation in the logical format.
        let dimensions = [2, 2];
        let bytes = values_to_bytes(&[0.75f32, -0.0, f32::NAN, -10.0]);
        let floats = ffi_buffer(FfiBufferType::F32, &bytes, &dimensions);
        let floats = unsafe { FfiBuffer::from_c_api(&floats) }?;
        assert_eq!(
            format_print_buffer("x", Some(DataType::F4E2M1FN), &floats, PrintBufferMemory::Host)?,
            "x: [[1, -0], [6, -6]]",
        );

        // Empty buffers may have a null data pointer and still render their outer dimensions.
        let dimensions = [2, 0];
        let empty = XLA_FFI_Buffer { data: std::ptr::null_mut(), ..ffi_buffer(FfiBufferType::F32, &[], &dimensions) };
        let empty = unsafe { FfiBuffer::from_c_api(&empty) }?;
        assert_eq!(format_print_buffer("x", None, &empty, PrintBufferMemory::Host)?, "x: [[], []]");
        Ok(())
    }

    #[test]
    fn test_read_print_buffer() -> Result<(), FfiError> {
        let dimensions = [2];
        let storage = [7, 9];
        let buffer = ffi_buffer(FfiBufferType::U8, &storage, &dimensions);
        let buffer = unsafe { FfiBuffer::from_c_api(&buffer) }?;
        let (_, bytes) = read_print_buffer(&buffer, PrintBufferMemory::Host)?;
        assert!(matches!(bytes, Cow::Borrowed(bytes) if std::ptr::eq(bytes, storage.as_slice())));

        // A non-empty byte-aligned buffer must have a data pointer.
        let null = XLA_FFI_Buffer { data: std::ptr::null_mut(), ..ffi_buffer(FfiBufferType::U8, &[], &dimensions) };
        let null = unsafe { FfiBuffer::from_c_api(&null) }?;
        assert!(matches!(
            read_print_buffer(&null, PrintBufferMemory::Host),
            Err(FfiError::Internal { message, .. })
                if message == "encountered null data pointer for a non-empty `ryft.print` input buffer",
        ));

        // Raw sub-byte buffers lack the packing information needed to read their storage.
        let packed = ffi_buffer(FfiBufferType::I4, &[0], &dimensions);
        let packed = unsafe { FfiBuffer::from_c_api(&packed) }?;
        assert!(matches!(
            read_print_buffer(&packed, PrintBufferMemory::Host),
            Err(FfiError::InvalidArgument { message, .. })
                if message == "the `ryft.print` custom call requires a byte-aligned value buffer, got `i4`",
        ));
        Ok(())
    }
}
