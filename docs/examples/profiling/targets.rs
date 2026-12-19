// ANCHOR: imports
use ryft::xla::{Error, Platform, ProfileGuidedOptimizationOptions, Session};
// ANCHOR_END: imports

// ANCHOR: main
/// Creates a session on `platform` that optimizes its `jit` functions with
/// profiles of their own executions where the platform can profile them.
fn new_session(
    platform: Platform,
    options: ProfileGuidedOptimizationOptions,
) -> Result<Session, Error> {
    let builder = Session::builder().platform(platform);
    match platform {
        Platform::Cuda | Platform::Rocm => {
            builder.profile_guided_optimization(options).build()
        }
        Platform::Auto
        | Platform::Cpu
        | Platform::Tpu
        | Platform::Neuron
        | Platform::Metal
        | Platform::Mps => builder.build(),
    }
}

fn main() -> Result<(), Error> {
    // Create a policy that collects two profiles in at most four attempts.
    // The other settings keep their defaults.
    let options = ProfileGuidedOptimizationOptions::new(2, 4)?;
    println!("warmup executions = {}", options.warmup_executions());
    println!("profiles = {}", options.profile_count());
    println!("attempts = {}", options.maximum_profile_attempts());
    println!("percentile = {}", options.aggregation_percentile());

    // Ask for a CPU session with the policy. The CPU plugin cannot profile,
    // so building the session fails.
    let builder = Session::builder().platform(Platform::Cpu);
    match builder.profile_guided_optimization(options).build() {
        Err(error @ Error::Compilation(_)) => println!("{error}"),
        Err(error) => return Err(error),
        Ok(_) => println!("the CPU session accepted the policy"),
    }

    // Supply the policy only on a platform that can profile.
    let session = new_session(Platform::Cpu, options)?;
    let policy = session.profile_guided_optimization();
    println!("policy of the CPU session = {policy:?}");
    assert_eq!(policy, None);

    Ok(())
}
// ANCHOR_END: main
