//! Fits a line to shuffled batches, saves the weights with the position of the loader and continues from there.
//!
//! ```sh
//! cargo run -p ryft --no-default-features --features checkpoints,datasets --example datasets_training
//! ```
//!
//! A run of six epochs saves a checkpoint in the middle of the fourth one. A second run starts from the checkpoint and
//! has to see the same batches and compute the same losses as the first one.

use std::error::Error;

use tempfile::tempdir;

use ryft::checkpoints::{Checkpointables, Context, SaveOptions, StatefulHandler};
use ryft::datasets::{DataLoader, DatasetError, FixedPlanner, Order, Remainder};
use ryft::{Array, ArrayType, Concretizable, DataType, Mul, ProgramError, Reduce, Sub, differentiate_at};

/// Number of examples in each batch.
const BATCH_SIZE: usize = 8;

/// Number of batches in each epoch.
const EPOCH_STEP_COUNT: usize = 5;

/// Save after the second batch of the fourth epoch.
const CHECKPOINT_STEP: usize = 3 * EPOCH_STEP_COUNT + 2;

/// Creates a loader for 40 points on the line `y = 2x`. Each row of a batch holds the input and target of one point.
fn loader() -> Result<DataLoader<(f32, f32)>, DatasetError> {
    let inputs = (0..BATCH_SIZE * EPOCH_STEP_COUNT).map(|index| index as f32 / 20.0 - 1.0).collect::<Vec<_>>();
    let planner = FixedPlanner::new(&inputs, 1, BATCH_SIZE, Remainder::Drop)?.with_order(Order::Shuffled { seed: 42 });
    let loader = DataLoader::new(inputs, planner, |_, inputs| Ok((inputs[0], 2.0 * inputs[0])))?;
    Ok(loader.with_epoch_count(6))
}

/// Computes the mean squared error of the line through the origin with the slope `weight`.
fn mean_squared_error<A: Mul + Sub + Reduce>(weight: A, (inputs, targets): (A, A)) -> Result<A, ProgramError> {
    let errors = inputs.mul(&weight)?.sub(&targets)?;
    errors.mul(&errors)?.mean(&[0])
}

/// Takes one gradient step and returns the loss before the step with the new weight.
fn update(weight: Array, rows: &[(f32, f32)]) -> Result<(f32, Array), ProgramError> {
    let (inputs, targets) = rows.iter().copied().unzip::<_, _, Vec<_>, Vec<_>>();
    let batch = (Array::vector(inputs)?, Array::vector(targets)?);

    let (loss, gradient) =
        differentiate_at(weight.clone()).with_captures(batch).value_and_gradient(mean_squared_error)?;
    let update = gradient.mul(&Array::scalar(0.5f32)?)?;
    Ok((loss.concretize()?, weight.sub(&update)?))
}

fn main() -> Result<(), Box<dyn Error>> {
    let directory = tempdir()?;
    let path = directory.path().join("checkpoint");
    let context = Context::default();
    let handler = StatefulHandler::Replicated;

    let mut training = loader()?;
    let mut weight = Array::scalar(0f32)?;
    let mut losses = Vec::new();
    while let Some(batch) = training.next().transpose()? {
        let (loss, next_weight) = update(weight, batch.value())?;
        weight = next_weight;
        losses.push(loss);

        // The loader may already be working on later batches. It saves the position after the last one it returned.
        if losses.len() == CHECKPOINT_STEP {
            let entries = Checkpointables::new()
                .with("weight", context.handler(), &weight)
                .with("loader", &handler, &training);
            context.save_checkpointables(&path, &entries, &SaveOptions::new())?;
        }
    }
    println!("trained for {} steps to a loss of {:.1e}", losses.len(), losses[losses.len() - 1]);

    let mut resumed = loader()?;
    let requests = (("weight", context.handler(), ArrayType::scalar(DataType::F32)), ("loader", handler, &mut resumed));
    let (mut weight, ()) = context.load_checkpointables(&path, requests)?;
    println!("continuing with epoch {} and step {}", resumed.state().epoch(), resumed.state().step());

    // Check each update against the uninterrupted run.
    for expected in &losses[CHECKPOINT_STEP..] {
        let batch = resumed.next().transpose()?.ok_or("the resumed run ended too early")?;
        let (loss, next_weight) = update(weight, batch.value())?;
        weight = next_weight;
        assert_eq!(loss, *expected);
    }
    assert!(resumed.next().is_none());

    Ok(())
}
