// ANCHOR: imports
use ryft::xla::{
    CompilationOptions, Error, PlacementOptions, Session, Type, Value,
    jit_statefully,
};
use ryft::{
    Array, Mul, Placement, ReferenceAddUpdate, ReferenceNew, ReferenceRead,
    ScanOptions, Sharding, differentiate_at, scan,
};
// ANCHOR_END: imports

// ANCHOR: main
/// Copies an array value to the host (i.e., to a Rust data structure).
fn host(value: &Value) -> Result<Array, Error> {
    let array = value.as_array().expect("reads return arrays");
    Ok(array.copy_to_host()?)
}

fn main() -> Result<(), Error> {
    // Create a session, which connects this program to the devices that
    // XLA can run on, and a function that places host arrays on a device.
    let session = Session::new()?;
    let device = |array: Array| -> Result<Value, Error> {
        Ok(Value::Array(session.place(array, PlacementOptions::default())?))
    };

    // Differentiate with respect to the contents of a reference. The
    // function adds the stored value to itself and returns the square of
    // the result.
    let state = device(Array::scalar(3.0f32)?)?.reference_new()?;
    let (value, gradient) = differentiate_at(state.clone())
        .value_and_gradient(|state| {
            state.add_update(&state.read()?)?;
            let doubled = state.read()?;
            doubled.mul(&doubled)
        })?;
    let (value, gradient) = (host(&value)?, host(&gradient)?);
    println!("value = {value}, gradient = {gradient}");
    println!("state after differentiation = {}", host(&state.read()?)?);

    // Compile for one device. A mesh names the devices a function may use,
    // and a mesh with no axes holds a single device.
    let mesh = session.mesh([])?;

    // Compile a function that carries a reference through a scan, which
    // runs the body once for each element of `values`. The body adds the
    // element into the reference, returns the reference as the next carry
    // and emits the total so far. A stateful dispatcher, unlike `jit`,
    // accepts references as inputs.
    let running_sum = jit_statefully::<(), (Type, Type), Type, _>(
        |(), (total, values)| {
            let (_, sums) = scan(
                |_, total, value| {
                    total.add_update(&value)?;
                    let sum = total.read()?;
                    Ok((total, sum))
                },
                total,
                values,
                ScanOptions::new(),
            )?;
            Ok(sums)
        },
        &session,
        CompilationOptions::new(mesh.clone()),
    );

    // Place the initial total with a replicated sharding over the mesh of
    // the compiled function. The function keeps the state of a reference
    // with a sharding over its mesh, and it rejects a reference whose array
    // does not carry that sharding.
    let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 0);
    let placement = Placement::new(mesh, replicated)?;
    let options = PlacementOptions::default().with_target(placement);
    let total = session.place(Array::scalar(0.0f32)?, options)?;
    let total = Value::Array(total).reference_new()?;
    let values = device(Array::vector(vec![1.0f32, 2.0, 3.0])?)?;

    // Run the compiled function. It returns the running sums, and the
    // final total is written back into the reference.
    let sums = running_sum.execute((), (total.clone(), values))?;
    println!("running sums = {}", host(&sums)?);
    println!("total after scan = {}", host(&total.read()?)?);

    assert_eq!(gradient, Array::scalar(24.0f32)?);
    assert_eq!(host(&total.read()?)?, Array::scalar(6.0f32)?);

    Ok(())
}
// ANCHOR_END: main
