//! Qualifies two alternative ways to double an input against ordinary XLA. This example intentionally
//! uses a CPU session without a native kernel compiler. Both definitions can run on the portable interpreter.
//! The report explains why the published CPU executable uses the ordinary reference.
//!
//! `cargo run -p ryft --example kernel_selection`

use std::error::Error;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use ryft::kernels::{KernelCatalog, KernelNumerics, KernelRequest};
use ryft::xla::{
    CompilationOptions, KernelRegion, KernelSelectionOptions, KernelTuner, KernelTuningBudget, PreparedKernel, Session,
};
use ryft::{Add, Array, ArrayType, ParameterProjection, Typed, kernel};

#[kernel]
fn double(
    #[input(data_type = F32, rank = 1)] input: &Array,
    #[output(data_type = F32, shape = [input.shape()[0]])] output: &mut Array,
) {
    let x = input.load();
    output.store(x + x);
}

#[kernel]
fn scale(
    #[input(data_type = F32, rank = 1)] input: &Array,
    #[output(data_type = F32, shape = [input.shape()[0]])] output: &mut Array,
) {
    output.store(input.load() * 2.0f32);
}

fn main() -> Result<(), Box<dyn Error>> {
    let session = Session::builder().plugin(ryft::pjrt::load_cpu_plugin()?).build()?;
    let mesh = session.mesh([])?;
    let environment = session.kernel_environment(&mesh)?;

    // Use the generated binder to declare a single public contract for independently authored definitions.
    let input = Array::vector(vec![-3.0f32, 0.0, 2.0])?;
    let expected = Array::vector(vec![-6.0f32, 0.0, 4.0])?;
    assert_eq!(double(&input)?, expected);
    assert_eq!(scale(&input)?, expected);
    let (sum, binder) = double::specialize(&input.r#type())?;
    let product = scale::definition(&input.r#type())?;
    let contract = binder.contract("double", 1, environment, KernelNumerics::Exact)?;

    // On a supported device supply each kernel's compiler binding in its own compilation options.
    let compilation = CompilationOptions::new(mesh);
    let reference = KernelRegion::new("ordinary", compilation.clone(), |inputs| {
        let inputs = inputs.project_parameters::<ArrayType>()?;
        Ok(vec![inputs[0].add(&inputs[0])?.into_value()])
    });
    let alternatives = vec![
        KernelRegion::kernel("add", compilation.clone(), &sum),
        KernelRegion::kernel("multiply", compilation, &product),
    ];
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

    // Selection and submission need no tracing closure, compiler or tuning pass.
    for _ in 0..2 {
        let selected = catalog.select(&contract, KernelRequest::new(1, 1))?;
        let outputs = selected.submit(vec![input.clone()], PreparedKernel::submit_host)?.r#await()?;
        let actual = outputs[0].as_array().unwrap().copy_to_host()?;
        assert_eq!(actual, expected);
        println!("{actual}");
    }
    Ok(())
}
