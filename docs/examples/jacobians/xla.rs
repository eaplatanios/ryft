// ANCHOR: imports
use ryft::xla::{PlacementOptions, Session};
use ryft::{
    Array, ArrayOperations, DotDimensionNumbers, Mul, Parameter, ParameterPath,
    Parameterized, ProgramError, Reduce, ReductionKind, Typed,
    differentiate_at,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create a session, which connects this program to the devices that
    // XLA can run on.
    let session = Session::new()?;

    // Create two signals of three samples each, one signal per row, and
    // copy them to a device.
    let signals = Array::matrix(2, 3, vec![-2.0f32, 0.0, 3.0, 1.0, 2.0, 2.0])?;
    let signals = session.place(signals, PlacementOptions::default())?;

    // Compute the Jacobian of the two energies with respect to the six
    // samples, once in forward mode and once in reverse mode. The function
    // has one input array and one output array, so each Jacobian holds a
    // single block.
    let forward =
        differentiate_at(signals.clone()).jacobian_forward(energies)?;
    let reverse = differentiate_at(signals).jacobian_reverse(energies)?;
    let forward = forward.into_values().remove(0).copy_to_host()?;
    let reverse = reverse.into_values().remove(0).copy_to_host()?;
    println!("forward: {} = {forward}", forward.r#type());
    println!("reverse: {} = {reverse}", reverse.r#type());
    assert_eq!(forward.elements::<f32>()?, reverse.elements::<f32>()?);

    // Create a linear layer, three examples and their targets, and copy
    // them to a device.
    let layer = Linear {
        weights: Array::matrix(2, 1, vec![0.5f32, -0.3])?,
        bias: Array::vector(vec![0.1f32])?,
    };
    let inputs = Array::matrix(3, 2, vec![1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0])?;
    let targets = Array::matrix(3, 1, vec![1.0f32, 2.0, 3.0])?;
    let (layer, inputs, targets) =
        session.place((layer, inputs, targets), PlacementOptions::default())?;

    // Compute the Hessian of the loss with respect to both leaves of the
    // layer. The examples and targets are captures.
    let hessian = differentiate_at(layer)
        .with_captures((inputs, targets))
        .hessian(loss)?;

    // Print every block next to the paths of the two leaves it relates.
    for block in hessian.iter_blocks() {
        let first = block.first_input_path();
        let second = block.second_input_path();
        let value = block.value().copy_to_host()?;
        let elements = value.elements::<f32>()?;
        println!("{first} / {second}: {} = {elements:.4?}", value.r#type());
    }

    // Read one block by its paths. The loss is a scalar, so its own path
    // is the root path.
    let weights = ParameterPath::root().field("weights");
    let bias = ParameterPath::root().field("bias");
    let block = hessian
        .block(&ParameterPath::root(), &weights, &bias)
        .ok_or("the Hessian has no such block")?;
    for element in block.value().copy_to_host()?.elements::<f32>()? {
        assert!((element - 4.0 / 3.0).abs() < 1e-6);
    }

    Ok(())
}
// ANCHOR_END: main
