// ANCHOR: imports
use ryft::xla::{
    CompilationOptions, Error, ExtentBucketing, InputExtentBucketing,
    PlacementOptions, Session, jit,
};
use ryft::{Array, ArrayType, Div, Mul, ProgramError, Reduce};
// ANCHOR_END: imports

// ANCHOR: power
/// Computes the mean power of one signal, its energy divided by its length.
fn power<A: Mul + Reduce>(samples: A) -> Result<A, ProgramError> {
    samples.mul(&samples)?.mean(&[0])
}
// ANCHOR_END: power

// ANCHOR: masked_power
/// Computes the mean power of the samples that `mask` marks with a one.
fn masked_power<A: Mul + Div + Reduce>(
    samples: A,
    mask: A,
) -> Result<A, ProgramError> {
    let energy = samples.mul(&samples)?.mul(&mask)?.sum(&[0])?;
    energy.div(&mask.sum(&[0])?)
}
// ANCHOR_END: masked_power

// ANCHOR: main
fn main() -> Result<(), Error> {
    // Create a session, which connects this program to the devices that
    // XLA can run on, and compile for one of its devices.
    let session = Session::new()?;
    let options = CompilationOptions::new(session.mesh([])?);

    // Create a dispatcher that compiles `power` once per distinct extent.
    let exact = jit::<_, ArrayType, ArrayType, _>(
        |(), samples| Ok(power(samples)?),
        &session,
        options.clone(),
    );

    // Let a second dispatcher see only the extents after manual padding.
    let padded = jit::<_, (ArrayType, ArrayType), ArrayType, _>(
        |(), (samples, mask)| Ok(masked_power(samples, mask)?),
        &session,
        options.clone(),
    );

    // Let Ryft pad the inputs to a third dispatcher. Axis 0 of input 0
    // and axis 0 of input 1 form one dimension, whose extents are bucketed
    // by powers of two.
    let bucketing = InputExtentBucketing::new()
        .with_axes([(0, 0), (1, 0)], ExtentBucketing::PowerOfTwo);
    let bucketed = jit::<_, (ArrayType, ArrayType), ArrayType, _>(
        |(), (samples, mask)| Ok(masked_power(samples, mask)?),
        &session,
        options.with_input_extent_bucketing(bucketing),
    );

    // Run all three on signals of six different lengths.
    let signals = [
        vec![-2.0f32, 0.0, 3.0],
        vec![1.0, 2.0, 2.0, 0.0],
        vec![1.0, -1.0, 1.0, -1.0, 2.0],
        vec![3.0, 0.0, 0.0, 4.0, 0.0, 1.0],
        vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 8.0],
        vec![2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
    ];
    let place = |values: Vec<f32>| {
        session.place(Array::vector(values)?, PlacementOptions::default())
    };
    let read = |output: ryft::xla::Array| {
        Ok::<_, Error>(output.copy_to_host()?.elements::<f32>()?[0])
    };
    println!("length  bound    exact   padded  bucketed");
    for samples in signals {
        let length = samples.len();
        let exact_power = read(exact.execute((), place(samples.clone())?)?)?;

        // Pad the samples with zeros to the bound of their bucket, and mark
        // the original samples with ones in a mask of the same extent.
        let bound = ExtentBucketing::PowerOfTwo.bound(length).unwrap();
        let mut padded_samples = samples.clone();
        padded_samples.resize(bound, 0.0);
        let mut mask = vec![1.0f32; length];
        mask.resize(bound, 0.0);
        let inputs = (place(padded_samples)?, place(mask)?);
        let padded_power = read(padded.execute((), inputs)?)?;

        // Pass the unpadded samples and a mask of ones to the bucketed
        // dispatcher, which pads both to the bound of their bucket.
        let inputs = (place(samples)?, place(vec![1.0f32; length])?);
        let bucketed_power = read(bucketed.execute((), inputs)?)?;

        println!(
            "{length:>6}  {bound:>5}  {exact_power:>7.4}  {padded_power:>7.4}  \
             {bucketed_power:>8.4}"
        );
        assert!((padded_power - exact_power).abs() < 1e-6);
        assert!((bucketed_power - exact_power).abs() < 1e-6);
    }

    // Compare how many versions each dispatcher prepared.
    let statistics = [
        ("exact", exact.statistics()),
        ("padded", padded.statistics()),
        ("bucketed", bucketed.statistics()),
    ];
    for (name, statistics) in statistics {
        println!(
            "{:<8}  misses = {}, hits = {}",
            name, statistics.dispatch_misses, statistics.dispatch_hits,
        );
    }

    Ok(())
}
// ANCHOR_END: main
