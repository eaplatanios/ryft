// ANCHOR: imports
use ryft::checkpoints::{
    Context, ParameterizedHandler, ParameterizedOptions, SaveOptions,
};
use ryft::{
    Array, ArrayOperations, ArrayType, DataType, FillLike, Parameter,
    Parameterized, ProgramError, Random, RandomAlgorithm, differentiate_at,
};
use ryft_optimizers::{
    Adam, AdamState, Optimizer, UpdateArguments, apply_updates,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create the initial state and train for two steps.
    let optimizer = Adam::new(0.1);
    let point = Point { x: Array::scalar(0f32)?, y: Array::scalar(1f32)? };
    let random_type = RandomAlgorithm::ThreeFry.state_type();
    let mut state = TrainingState {
        optimizer: optimizer.initialize(&point)?,
        point,
        random: Array::from_elements(random_type, &[42u64, 0])?,
    };
    for _ in 0..2 {
        state = train_step(&optimizer, state)?;
    }

    // Save the whole state with the default context, which writes host
    // arrays to a safetensors file.
    let directory = tempfile::tempdir()?;
    let path = directory.path().join("checkpoint");
    let context = Context::default();
    context.save(&path, &state, &SaveOptions::new())?;

    // List what the checkpoint holds without reading any array.
    let saved = context.state_metadata(&path)?;
    for parameter in saved.metadata().parameters() {
        let path = parameter.path().to_string();
        let (data_type, shape) = (parameter.data_type(), parameter.shape());
        println!("{path:<34} {data_type:?} {shape:?}");
    }

    // Load the state into its own parameter types.
    let restored = context.load(&path, state.parameter_types()?)?;
    assert_eq!(restored.point.coordinates()?, state.point.coordinates()?);
    assert!(restored.random == state.random);

    // Try to load only the point, first with the default context and then
    // with a handler that selects `$.point` and may leave arrays unread.
    let point_types = state.point.parameter_types()?;
    if let Err(error) = context.load(&path, point_types.clone()) {
        println!("error: {error}");
    }
    let options = ParameterizedOptions::new()
        .with_prefix("$.point")
        .with_partial_load(true);
    let handler = ParameterizedHandler::default().with_options(options);
    let point = Context::new(handler).load(&path, point_types)?;
    println!("point = {:.4?}", point.coordinates()?);

    Ok(())
}
// ANCHOR_END: main
