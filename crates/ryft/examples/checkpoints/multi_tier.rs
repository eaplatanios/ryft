//! Keeps local snapshots on two node mounts and durable checkpoints on shared storage, as in the "Recovering Between
//! Durable Saves" section of the `ryft-checkpoints` README, and saves step 20 in the background.
//!
//! It needs writable mounts at `/mnt/node-a` and `/mnt/node-b` and a durable root at `/mnt/durable`. The
//! `checkpoints_recovery` example simulates the mounts in temporary directories instead. Run this one with
//! `cargo run -p ryft --no-default-features --features checkpoints --example checkpoints_multi_tier`.

use ryft::Array;
use ryft::checkpoints::{
    CheckpointerOptions, Context, FixedIntervalPolicy, LatestN, MultiTierCheckpointer, SaveOptions, SaveOutcome,
    SnapshotOptions,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let nodes = [("a", "/mnt/node-a"), ("b", "/mnt/node-b")];
    let snapshots = SnapshotOptions::new("experiment-7", nodes, 64 << 30).with_interval(5).with_max_to_keep(2);
    let durable = CheckpointerOptions::new()
        .with_save_decision_policy(FixedIntervalPolicy::new(20)?)
        .with_preservation_policy(LatestN::new(3));
    let mut writer = MultiTierCheckpointer::new("/mnt/durable", Context::default(), durable, snapshots)?;

    // Step 20 is a multiple of both intervals, so both tiers accept it.
    let state = (Array::vector(vec![2.0f32, -1.0])?, Array::scalar(0.5f32)?);
    let outcome = writer.save_async(20, state.clone(), SaveOptions::new())?;
    assert_eq!(outcome, SaveOutcome::Saving);

    // Training can continue here while the worker saves step 20.
    writer.wait()?;
    Ok(())
}
