// ANCHOR: imports
use std::error::Error;
use std::sync::Arc;

use ryft::pjrt::Client;
use ryft::pjrt::extensions::ffi::{
    FfiBufferType, FfiCallFrame, FfiError, FfiExecutionStage, FfiHandler,
    FfiHandlerTraits, FfiInput, FfiOutput, FfiTypeId, XLA_FFI_CallFrame,
    XLA_FFI_Error, XLA_FFI_Handler,
};
use ryft::xla::{
    CustomCallOperationExtension, PlacementOptions, Platform, RuntimeError,
    RuntimeExtension, RuntimeExtensions, RuntimeProvider, RuntimeRequirement,
    Session,
};
use ryft::{Array, ArrayType, CustomCall, CustomCallOperation, DataType};
// ANCHOR_END: imports

// ANCHOR: handler
/// Name under which the handler is registered and which custom calls target.
const ENERGY_TARGET: &str = "guide.energy";

/// Answers metadata queries for [`ENERGY_TARGET`] and dispatches executions
/// of the custom call.
unsafe extern "C" fn energy_handler(
    frame: *mut XLA_FFI_CallFrame,
) -> *mut XLA_FFI_Error {
    // SAFETY: Only XLA calls this function, as the registered handler, and
    // it passes a call frame whose handles stay live until this function
    // returns, which is what `dispatch` requires of `frame`.
    unsafe {
        FfiHandler::dispatch(frame, FfiTypeId::UNKNOWN, |frame| {
            match frame.stage() {
                FfiExecutionStage::Execution => native_energy(frame),
                _ => Ok(()),
            }
        })
    }
}

/// Writes the sum of the squares of the rank-1 `f32` input of `frame` to its
/// scalar `f32` output, and reports the first sample that is not finite.
fn native_energy(frame: &FfiCallFrame<'_>) -> Result<(), FfiError> {
    // Check the buffers against the declaration of the custom call.
    if frame.input_count() != 1 || frame.output_count() != 1 {
        let message = "expected one input and one output";
        return Err(FfiError::invalid_argument(message));
    }
    let FfiInput::Buffer { buffer: samples } = frame.input(0)?;
    let FfiOutput::Buffer { buffer: energy } = frame.output(0)?;
    let count = samples.element_count()?;
    samples.validate_type_and_shape(FfiBufferType::F32, &[count], "input")?;
    energy.validate_type_and_shape(FfiBufferType::F32, &[], "output")?;

    // Read the data pointers and check that they are usable.
    // SAFETY: `data` reads the buffer descriptors, which XLA keeps live for
    // the duration of the call.
    let (samples, energy) = unsafe { (samples.data(), energy.data()) };
    let (samples, energy) = (samples.cast::<f32>(), energy.cast::<f32>());
    if samples.is_null() || energy.is_null() {
        return Err(FfiError::invalid_argument("missing buffer data"));
    }
    if !samples.is_aligned() || !energy.is_aligned() {
        return Err(FfiError::invalid_argument("misaligned buffer data"));
    }

    // Compute the energy from the input.
    // SAFETY: The handler is registered for the CPU platform only, so the
    // pointer refers to host memory. XLA allocates the input for the `count`
    // `f32`s that its descriptor declares and finishes writing them before
    // the call. Nothing writes to them while the slice lives, because XLA
    // does not and the custom call declares no input-output alias, so the
    // output does not overlap them. The slice does not outlive the call.
    let samples = unsafe { std::slice::from_raw_parts(samples, count) };
    let mut sum = 0.0f32;
    for (index, sample) in samples.iter().enumerate() {
        if !sample.is_finite() {
            let message = format!("sample {index} is not finite");
            return Err(FfiError::invalid_argument(message));
        }
        sum += sample * sample;
    }

    // Write the energy to the output.
    // SAFETY: The output is host memory that holds one aligned `f32`, and
    // XLA gives this call exclusive access to it until the call returns.
    unsafe { energy.write(sum) };

    Ok(())
}
// ANCHOR_END: handler

// ANCHOR: provider
/// Identifier of the runtime contract that [`ENERGY_TARGET`] calls require.
const ENERGY_RUNTIME: &str = "guide.energy";

/// Registers [`energy_handler`] for the CPU client of a session.
struct EnergyProvider;

impl RuntimeProvider for EnergyProvider {
    fn identifier(&self) -> &str {
        ENERGY_RUNTIME
    }

    fn initialize(
        &self,
        client: &'static Client<'static>,
        requirement: &RuntimeRequirement,
    ) -> Result<Arc<dyn RuntimeExtension>, ryft::xla::Error> {
        // Accept version 1 of the contract on CPU clients only.
        if requirement.abi_version() != 1 {
            return Err(RuntimeError::UnsupportedVersion {
                identifier: ENERGY_RUNTIME.to_string(),
                version: requirement.abi_version(),
            }
            .into());
        }
        let platform = client.platform_name()?;
        if !platform.eq_ignore_ascii_case("cpu") {
            return Err(RuntimeError::UnsupportedPlatform {
                identifier: ENERGY_RUNTIME.to_string(),
                platform: platform.into_owned(),
            }
            .into());
        }

        // Register the handler. XLA accepts registering the same handler
        // again, so a retried initialization does not fail here.
        let handler = FfiHandler::from(energy_handler as XLA_FFI_Handler);
        client.register_ffi_handler(
            ENERGY_TARGET,
            "cpu",
            handler,
            FfiHandlerTraits::NONE,
        )?;
        Ok(Arc::new(EnergyRuntime))
    }
}

/// Runtime extension of [`EnergyProvider`]. The handler keeps no state, so
/// it uses the default validation and preparation.
struct EnergyRuntime;

impl RuntimeExtension for EnergyRuntime {}
// ANCHOR_END: provider

// ANCHOR: main
fn main() -> Result<(), Box<dyn Error>> {
    // Create a CPU session whose runtime extensions include the provider.
    let extensions =
        RuntimeExtensions::new().with_provider(Arc::new(EnergyProvider))?;
    let session = Session::builder()
        .platform(Platform::Cpu)
        .runtime_extensions(extensions)
        .build()?;

    // Declare the target and its scalar output. The runtime requirement
    // tells the session to initialize the provider before the call.
    let requirement = RuntimeRequirement::new(ENERGY_RUNTIME, 1)?;
    let call = CustomCallOperation::new(
        ENERGY_TARGET,
        vec![ArrayType::scalar(DataType::F32)],
    )
    .with_runtime_requirements([requirement])?;

    // Call the handler on samples in the session, and check the result on
    // the host.
    let samples = Array::vector(vec![-2.0f32, 0.0, 3.0])?;
    let samples = session.place(samples, PlacementOptions::default())?;
    let energy = CustomCall::custom_call(&call, [&samples])?.remove(0);
    let energy = energy.copy_to_host()?.elements::<f32>()?;
    println!("energy = {energy:?}");
    assert_eq!(energy, vec![13.0]);

    // Trigger an error in the handler. If submission succeeds, wait for
    // the output to observe any error reported during execution.
    let samples = Array::vector(vec![-2.0f32, f32::NAN, 3.0])?;
    let samples = session.place(samples, PlacementOptions::default())?;
    let failure = match CustomCall::custom_call(&call, [&samples]) {
        Err(error) => error.to_string(),
        Ok(outputs) => match outputs[0].block_until_ready() {
            Err(error) => error.to_string(),
            Ok(()) => return Err("the handler accepted a NaN".into()),
        },
    };
    assert!(failure.contains("sample 1 is not finite"), "{failure}");
    println!("error: {failure}");

    // Require the same runtime in a session without the provider. The
    // session rejects the call before submitting it to the device.
    let plain = Session::builder().platform(Platform::Cpu).build()?;
    let samples = Array::vector(vec![-2.0f32, 0.0, 3.0])?;
    let samples = plain.place(samples, PlacementOptions::default())?;
    let failure = match CustomCall::custom_call(&call, [&samples]) {
        Err(error) => error.to_string(),
        Ok(_) => {
            return Err("the session ran a call without its runtime".into());
        }
    };
    assert!(failure.contains("no provider is configured"), "{failure}");
    assert!(failure.contains(ENERGY_RUNTIME), "{failure}");
    println!("error: {failure}");

    Ok(())
}
// ANCHOR_END: main
