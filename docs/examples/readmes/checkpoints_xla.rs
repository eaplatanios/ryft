// ANCHOR: program
use std::sync::Arc;

use ryft::checkpoints::{
    Checkpointer, CheckpointerOptions, Context, ParameterizedHandler,
    ParameterizedOptions, SafetensorsFormat, SaveOptions, XlaArrayHandler,
};
use ryft::xla::Session;
use ryft::{
    Array, ArrayType, DataType, ParameterPath, Parameterized, Sharding,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Save a table of two embeddings and their optimizer state on the host.
    let directory = tempfile::tempdir()?;
    let path = directory.path().join("original");
    let table = Array::matrix(2, 2, vec![1f32, 2.0, 3.0, 4.0])?;
    let moments = Array::matrix(2, 2, vec![0f32; 4])?;
    Context::default().save(&path, &(table, moments), &SaveOptions::new())?;

    // Create a session and choose a mesh of one device. Replicate both
    // dimensions of the destination table on that mesh.
    let session = Session::new()?;
    let mesh = session.mesh([])?;
    let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 2);

    // Restore only the first entry of the pair. Give the new row the same
    // zero value in both columns.
    let options = ParameterizedOptions::new()
        .with_prefix("$.0")
        .with_partial_load(true)
        .with_shape_adjustment(Array::scalar(0.0f32)?);
    let arrays = XlaArrayHandler::new(&session, mesh);
    let handler =
        ParameterizedHandler::new(arrays, Arc::new(SafetensorsFormat))
            .with_options(options);
    let target =
        ArrayType::new_static(DataType::F32, [3, 2]).with_sharding(sharding)?;
    let context = Context::new(handler);
    let embeddings = context.load(&path, target)?;
    let expected = vec![1f32, 2.0, 3.0, 4.0, 0.0, 0.0];
    assert_eq!(embeddings.copy_to_host()?.elements::<f32>()?, expected);

    // Create a checkpointer to save the table by step. The table is now the
    // root, so reset the options that selected an entry of a pair.
    let handler =
        context.handler().clone().with_options(ParameterizedOptions::new());
    let mut checkpointer = Checkpointer::new(
        directory.path().join("resized"),
        Context::new(handler),
        CheckpointerOptions::new(),
    )?;

    // Stage the table before returning so the next update can donate it.
    let state = embeddings;
    let step = 1;
    let will_donate = ParameterPath::is_root;
    let options = SaveOptions::new();
    let started =
        checkpointer.save_staged_async(step, &state, options, |path, _| {
            usize::from(will_donate(path))
        })?;

    // Start the next update here, then check for any save error.
    if started {
        checkpointer.wait()?;
    }

    // Restore the staged snapshot and check that the new row survived.
    assert!(started);
    let restored = checkpointer.load(Some(step), state.parameter_types()?)?;
    assert_eq!(restored.copy_to_host()?.elements::<f32>()?, expected);
    checkpointer.close()?;

    Ok(())
}
// ANCHOR_END: program
