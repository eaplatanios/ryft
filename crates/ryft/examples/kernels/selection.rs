//! Compares two kernels for doubling a vector with an ordinary XLA addition. Both kernels run in the host
//! interpreter. The CPU session has no native kernel compiler, so [`KernelTuner`] selects the XLA addition.
//!
//! ```sh
//! cargo run -p ryft --example kernels_selection
//! ```

use std::error::Error;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use ryft::kernels::{KernelCatalog, KernelNumerics, KernelRequest};
use ryft::xla::{
    CompilationOptions, KernelRegion, KernelSelectionOptions, KernelTuner, KernelTuningBudget, PreparedKernel, Session,
};
use ryft::{Add, Array, ArrayType, ParameterProjection, Typed, kernel};

/// Doubles each element by adding the vector to itself.
#[kernel]
fn double(
    #[input(data_type = F32, rank = 1)] input: &Array,
    #[output(data_type = F32, shape = [input.shape()[0]])] output: &mut Array,
) {
    let x = input.load();
    output.store(x + x);
}

/// Implements the same operation with a scalar multiplier.
#[kernel]
fn scale(
    #[input(data_type = F32, rank = 1)] input: &Array,
    #[output(data_type = F32, shape = [input.shape()[0]])] output: &mut Array,
) {
    output.store(input.load() * 2.0f32);
}

/// Prepares the alternatives once and submits three requests using the selected executable.
fn main() -> Result<(), Box<dyn Error>> {
    let session = Session::builder().plugin(ryft::pjrt::load_cpu_plugin()?).build()?;
    let mesh = session.mesh([])?;
    let environment = session.kernel_environment(&mesh)?;

    // On host arrays the generated functions interpret the kernels. This checks their arithmetic independently
    // of whether the device can compile them.
    let input = Array::vector(vec![-3.0f32, 0.0, 2.0])?;
    let expected = Array::vector(vec![-6.0f32, 0.0, 4.0])?;
    assert_eq!(double(&input)?, expected);
    assert_eq!(scale(&input)?, expected);

    // Specialization fixes the input type, including the vector length. The binder describes what a caller sees,
    // so both implementations can share one contract even though their instructions differ.
    let (sum, binder) = double::specialize(&input.r#type())?;
    let product = scale::definition(&input.r#type())?;
    let contract = binder.contract("double", 1, environment, KernelNumerics::Exact)?;

    // XLA can lower the ordinary addition directly. An explicit kernel also needs a compiler binding in its
    // compilation options. Leaving those bindings out lets us see the reasons for rejection in the report.
    let compilation = CompilationOptions::new(mesh);
    let reference = KernelRegion::new("ordinary", compilation.clone(), |inputs| {
        let inputs = inputs.project_parameters::<ArrayType>()?;
        Ok(vec![inputs[0].add(&inputs[0])?.into_value()])
    });
    let alternatives = vec![
        KernelRegion::kernel("add", compilation.clone(), &sum),
        KernelRegion::kernel("multiply", compilation, &product),
    ];

    // Try up to three candidates with one warmup and five timed calls each. The expected output gives the tuner
    // an independent check on the reference as well as the alternatives.
    let budget = KernelTuningBudget::new(3, 1, 5, Duration::from_secs(30))?;
    let options = KernelSelectionOptions::new(budget, b"doubling-v1").with_expected(vec![vec![expected.clone()]]);
    let mut catalog = KernelCatalog::new(0);
    let report = KernelTuner::for_session(&session).prepare_contract(
        &session,
        &contract,
        reference,
        alternatives,
        &[vec![input.clone()]],
        &options,
        &AtomicBool::new(false),
        &mut catalog,
        1,
    )?;

    for candidate in report.candidates() {
        if let Some(reason) = candidate.rejection() {
            println!("Skipped {} at {} because {reason}", candidate.name(), candidate.location());
        }
    }
    println!("Selected {}", report.winner());

    // Each request asks for generation 1 and one active work item. The catalog can reuse the prepared executable
    // without tracing again. Waiting on the submission gives us device outputs to read back.
    let selected = catalog.select(&contract, KernelRequest::new(1, 1))?;
    let outputs = selected.submit(vec![input.clone()], PreparedKernel::submit_host)?.r#await()?;
    assert_eq!(outputs[0].as_array().unwrap().copy_to_host()?, expected);

    // Calls that share read-only inputs can upload them once and submit the device arrays directly. Cloning the
    // arrays reuses their buffers without another host transfer.
    let selected = catalog.select(&contract, KernelRequest::new(1, 1))?;
    let program = selected.program();
    let resident = program.upload(&[input])?;
    for _ in 0..2 {
        let outputs = program.submit(resident.clone()).r#await()?;
        assert_eq!(outputs[0].as_array().unwrap().copy_to_host()?, expected);
    }

    Ok(())
}
