//! Coordinate processes writing one checkpoint to shared storage.
//!
//! Every process calls [`Context::save_checkpointables`](crate::Context::save_checkpointables) for the same steps,
//! with the same destination and checkpointables in the same order. Give each process its own index in
//! [`MultiprocessingOptions`] and configure the same primary process and [`ProcessBarrier`] in each
//! [`Context`](crate::Context). The primary prepares the directory and publishes the checkpoint once all writers
//! finish.
//!
//! # What Each Process Waits For
//!
//! Each barrier key combines a phase name with the destination path. For a checkpoint at `run/10`, all processes first
//! wait on `save_start:run/10`. Using a different path on one process leaves the others waiting on a different key.
//!
//!   | Barrier             | Work after all processes arrive                                                |
//!   |---------------------|--------------------------------------------------------------------------------|
//!   | `save_start`        | The primary checks the destination, clears stale work and creates directories. |
//!   | `directory_created` | Each process calls the savers in order, using the same directories.            |
//!   | `write_complete`    | The primary writes checkpoint metadata and publishes by rename or commit file. |
//!   | `commit_complete`   | Peers return. The primary runs each handler's finalization hook.               |
//!
//! [`CheckpointableSaver::save`](crate::CheckpointableSaver::save) receives the calling process's
//! role. For a [replicated value](crate::StatefulHandler::Replicated), only the primary writes.
//! For [per-process state](crate::StatefulHandler::PerProcess), each process writes to its own subdirectory.
//! Use the same process count and assign each process the same data shard when restoring that state.
//!
//! Peers can return before [`CheckpointableHandler::finalize`](crate::CheckpointableHandler::finalize) finishes,
//! so they may never see an error from a hook.
//!
//! # Writing Distributed Arrays
//!
//! With the `xla` feature, `XlaArrayHandler` assigns each distinct tile to one writer. Processes agree on format
//! options, parameter order, shard assignments and how to write the arrays before filling the final files. On shared
//! file systems, they write disjoint ranges directly. On object stores, each writer can write its Zarr chunks directly
//! when every chunk belongs to one tile. For other arrays, the processes stage tiles during preparation and stream them
//! into the final files. The primary removes the temporary files after every writer finishes.
//!
//! Loading needs no save barriers. Each process reads the ranges its devices need.
//!
//! # Choosing Steps and Handling Failures
//!
//! Each [`Checkpointer`](crate::Checkpointer) decides locally whether to save. The primary never broadcasts a decision.
//! When processes save together, each waits for its previous asynchronous save before deciding on the next step. This
//! keeps the default policy in agreement.
//!
//! Custom policies must agree too. [`FixedIntervalPolicy`](crate::FixedIntervalPolicy) depends only on the step. A
//! local clock or [`PreemptionSignal`](crate::PreemptionSignal) can differ between processes. If only some processes
//! skip a step, the others wait at a barrier.
//!
//! Set a [timeout](MultiprocessingOptions::with_barrier_timeout) in production so peers can stop waiting when a process
//! fails. End the job after a failed shared save. Processes may have completed different numbers of barrier rounds, so
//! a retry can pair waits from different saves.

use std::collections::HashMap;
use std::fmt::{Debug, Formatter};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::CheckpointError;

/// Synchronizes all writers at one phase of a shared save.
///
/// Implement this trait with the distributed runtime's barrier or a coordination service's key-value store.
/// Each reuse of a key starts another round, so an arrival in an earlier round must never release a later one.
pub trait ProcessBarrier: Debug + Send + Sync {
    /// Waits until every participant reaches the same `key` in this round. `None` leaves the timeout to the
    /// implementation.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::Barrier`] if the wait times out or coordination fails.
    fn wait(&self, key: &str, timeout: Option<Duration>) -> Result<(), CheckpointError>;
}

/// A [`ProcessBarrier`] for a fixed number of threads in one process. Use it to test a shared save with one thread
/// standing in for each process.
///
/// The last arrival releases the other threads waiting on that key and starts the next round. A thread that times out
/// withdraws its own arrival. Other threads keep waiting. Without a timeout, the wait can last indefinitely.
pub struct LocalProcessBarrier {
    /// Number of participants that every round waits for.
    participant_count: usize,

    /// Current round for each key, retained so callers can reuse keys across saves.
    rounds: Mutex<HashMap<String, LocalBarrierRound>>,

    /// Shared by all keys. Each waiter checks its own key and round after waking.
    condition: Condvar,
}

impl LocalProcessBarrier {
    /// Creates a barrier that releases each round when `participant_count` threads arrive. A count of zero or one lets
    /// each caller proceed immediately.
    #[inline]
    pub fn new(participant_count: usize) -> Self {
        Self { participant_count, rounds: Mutex::new(HashMap::new()), condition: Condvar::new() }
    }

    /// Returns the number of participants that every round waits for.
    #[inline]
    pub fn participant_count(&self) -> usize {
        self.participant_count
    }
}

impl Debug for LocalProcessBarrier {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("LocalProcessBarrier")
            .field("participant_count", &self.participant_count)
            .finish()
    }
}

impl ProcessBarrier for LocalProcessBarrier {
    fn wait(&self, key: &str, timeout: Option<Duration>) -> Result<(), CheckpointError> {
        let start = Instant::now();
        let mut rounds = self.rounds.lock().expect("the process barrier lock was poisoned");
        let round = rounds.entry(key.to_string()).or_default();
        let generation = round.generation;
        round.arrived += 1;
        if round.arrived >= self.participant_count {
            round.arrived = 0;
            round.generation += 1;
            self.condition.notify_all();
            return Ok(());
        }

        // All keys share the condition variable. Check this key's generation because the next round may already have
        // arrivals by the time this waiter reacquires the lock.
        loop {
            let round = rounds.get_mut(key).unwrap();
            if round.generation != generation {
                return Ok(());
            }

            let Some(timeout) = timeout else {
                rounds = self.condition.wait(rounds).expect("the process barrier lock was poisoned");
                continue;
            };

            let remaining = timeout.saturating_sub(start.elapsed());
            if remaining.is_zero() {
                // Withdraw only this arrival. Otherwise, a later caller could complete the round without this
                // participant.
                let arrived = round.arrived;
                round.arrived -= 1;
                return Err(CheckpointError::Barrier {
                    key: key.to_string(),
                    message: format!("timed out after {arrived} of {} participants arrived", self.participant_count),
                });
            }

            rounds = self.condition.wait_timeout(rounds, remaining).expect("the process barrier lock was poisoned").0;
        }
    }
}

/// Identifies this process and controls how it coordinates a save with its peers.
///
/// The default is one process acting as its own primary, with no barrier. To share a checkpoint, give every process
/// a distinct index and supply a [barrier](Self::with_barrier). For separate checkpoints on local disks, set
/// [`Self::with_primary_process`] to `None` so each process publishes its own checkpoint.
#[derive(Clone)]
pub struct MultiprocessingOptions {
    /// Zero-based index of this process.
    process_index: usize,

    /// Total number of processes, including this one.
    process_count: usize,

    /// Process responsible for the directory, or `None` when each process manages its own.
    primary_process: Option<usize>,

    /// Barrier required when several processes save one shared checkpoint.
    barrier: Option<Arc<dyn ProcessBarrier>>,

    /// Time limit passed to each barrier wait. `None` selects the implementation's default.
    barrier_timeout: Option<Duration>,
}

impl MultiprocessingOptions {
    /// Identifies this process by its zero-based `process_index` among `process_count` processes. Process 0 is the
    /// primary. No barrier or timeout is configured. For a shared save with more than one process, add a barrier with
    /// [`Self::with_barrier`].
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidArgument`] if `process_index >= process_count`, including a count of zero.
    #[inline]
    pub fn new(process_index: usize, process_count: usize) -> Result<Self, CheckpointError> {
        validate_process_index(process_index, process_count)?;
        Ok(Self { process_index, process_count, primary_process: Some(0), barrier: None, barrier_timeout: None })
    }

    /// Selects the process that creates, publishes and deletes the checkpoint directory. With `None`, each process
    /// takes on those duties and must save to its own directory (e.g., on local disk). Any configured barrier still
    /// applies.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidArgument`] if the supplied index is at least the process count.
    pub fn with_primary_process(mut self, primary_process: Option<usize>) -> Result<Self, CheckpointError> {
        if let Some(primary_process) = primary_process
            && primary_process >= self.process_count
        {
            return Err(CheckpointError::InvalidArgument {
                message: format!(
                    "primary process {} is not smaller than the process count {}",
                    primary_process, self.process_count,
                ),
            });
        }
        self.primary_process = primary_process;
        Ok(self)
    }

    /// Uses `barrier` to synchronize all participating processes at each phase of a save.
    #[inline]
    pub fn with_barrier(mut self, barrier: Arc<dyn ProcessBarrier>) -> Self {
        self.barrier = Some(barrier);
        self
    }

    /// Sets the time limit for each [`ProcessBarrier::wait`] separately. With `None`, [`LocalProcessBarrier`] waits
    /// indefinitely and `XlaProcessBarrier` (with the `xla` feature) uses a 24-hour timeout.
    #[inline]
    pub fn with_barrier_timeout(mut self, barrier_timeout: Option<Duration>) -> Self {
        self.barrier_timeout = barrier_timeout;
        self
    }

    /// Returns this process's zero-based index.
    #[inline]
    pub fn process_index(&self) -> usize {
        self.process_index
    }

    /// Returns the total number of processes, including this one.
    #[inline]
    pub fn process_count(&self) -> usize {
        self.process_count
    }

    /// Returns the primary process's index, or `None` when each process manages its own directory.
    #[inline]
    pub fn primary_process(&self) -> Option<usize> {
        self.primary_process
    }

    /// Returns the configured [`ProcessBarrier`], if any.
    #[inline]
    pub fn barrier(&self) -> Option<&Arc<dyn ProcessBarrier>> {
        self.barrier.as_ref()
    }

    /// Returns the time limit per barrier wait, or `None` for the barrier's default.
    #[inline]
    pub fn barrier_timeout(&self) -> Option<Duration> {
        self.barrier_timeout
    }

    /// Returns `true` if this process manages the directory, including when every process acts as its own primary.
    #[inline]
    pub fn is_primary(&self) -> bool {
        self.primary_process.is_none_or(|primary_process| primary_process == self.process_index)
    }

    /// Checks that processes sharing a primary can synchronize before any of them modifies shared storage.
    pub(crate) fn validate_barrier(&self) -> Result<(), CheckpointError> {
        if self.process_count > 1 && self.primary_process.is_some() && self.barrier.is_none() {
            return Err(CheckpointError::InvalidArgument {
                message: format!("{} processes that share a primary process need a barrier", self.process_count),
            });
        }
        Ok(())
    }

    /// Waits on `key` using the configured barrier and timeout. A single process or processes with independent
    /// checkpoints can proceed immediately if no barrier is configured.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`ProcessBarrier::wait`]. Returns [`CheckpointError::InvalidArgument`] if multiple
    /// processes share a primary without a barrier. Peers would have no way to tell when the checkpoint was published.
    pub(crate) fn synchronize(&self, key: &str) -> Result<(), CheckpointError> {
        self.validate_barrier()?;
        if let Some(barrier) = &self.barrier {
            barrier.wait(key, self.barrier_timeout)?;
        }
        Ok(())
    }
}

impl Default for MultiprocessingOptions {
    #[inline]
    fn default() -> Self {
        Self { process_index: 0, process_count: 1, primary_process: Some(0), barrier: None, barrier_timeout: None }
    }
}

impl Debug for MultiprocessingOptions {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("MultiprocessingOptions")
            .field("process_index", &self.process_index)
            .field("process_count", &self.process_count)
            .field("primary_process", &self.primary_process)
            .field("barrier", &self.barrier)
            .field("barrier_timeout", &self.barrier_timeout)
            .finish()
    }
}

/// Arrivals and generation for one reusable [`LocalProcessBarrier`] key.
#[derive(Default)]
struct LocalBarrierRound {
    /// Participants that have arrived in this round and have not timed out.
    arrived: usize,

    /// Completed rounds. A change releases waiters from the previous round.
    generation: u64,
}

/// Checks that the zero-based index identifies a process in this group.
pub(crate) fn validate_process_index(process_index: usize, process_count: usize) -> Result<(), CheckpointError> {
    if process_index >= process_count {
        return Err(CheckpointError::InvalidArgument {
            message: format!("process index {process_index} is not smaller than the process count {process_count}"),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::thread;

    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn test_local_process_barrier_new() {
        let barrier = LocalProcessBarrier::new(0);
        assert_eq!(barrier.participant_count(), 0);
        assert_eq!(format!("{barrier:?}"), "LocalProcessBarrier { participant_count: 0 }");
        assert_eq!(barrier.wait("empty", Some(Duration::ZERO)), Ok(()));
        assert_eq!(LocalProcessBarrier::new(1).wait("single", Some(Duration::ZERO)), Ok(()));
    }

    #[test]
    fn test_local_process_barrier_wait() {
        let barrier = LocalProcessBarrier::new(3);
        let timeout = Some(Duration::from_secs(10));

        // The last participant can start a new round before the previous waiters wake up.
        thread::scope(|scope| {
            for _ in 0..3 {
                scope.spawn(|| {
                    assert_eq!(barrier.wait("round", timeout), Ok(()));
                    assert_eq!(barrier.wait("round", timeout), Ok(()));
                });
            }
        });
        assert_eq!(
            barrier.wait("round", Some(Duration::ZERO)),
            Err(CheckpointError::Barrier {
                key: "round".to_string(),
                message: "timed out after 1 of 3 participants arrived".to_string(),
            }),
        );
    }

    #[test]
    fn test_local_process_barrier_wait_timeout() {
        let barrier = LocalProcessBarrier::new(2);

        // A leaked arrival from the first wait would make the second succeed.
        for _ in 0..2 {
            assert_eq!(
                barrier.wait("partial", Some(Duration::ZERO)),
                Err(CheckpointError::Barrier {
                    key: "partial".to_string(),
                    message: "timed out after 1 of 2 participants arrived".to_string(),
                }),
            );
        }
    }

    #[test]
    fn test_multiprocessing_options_new() {
        let options = MultiprocessingOptions::new(1, 3).unwrap();
        assert_eq!((options.process_index(), options.process_count(), options.primary_process()), (1, 3, Some(0)));
        assert!(!options.is_primary());
        assert!(options.barrier().is_none());
        assert_eq!(options.barrier_timeout(), None);
        assert!(matches!(
            MultiprocessingOptions::new(3, 3),
            Err(CheckpointError::InvalidArgument { message })
                if message == "process index 3 is not smaller than the process count 3",
        ));
    }

    #[test]
    fn test_multiprocessing_options_with_primary_process() {
        let options = MultiprocessingOptions::new(1, 3).unwrap();
        assert!(options.clone().with_primary_process(Some(1)).unwrap().is_primary());
        assert!(options.clone().with_primary_process(None).unwrap().is_primary());
        assert!(matches!(
            options.with_primary_process(Some(3)),
            Err(CheckpointError::InvalidArgument { message })
                if message == "primary process 3 is not smaller than the process count 3",
        ));
    }

    #[test]
    fn test_multiprocessing_options_synchronize() {
        // A shared directory requires a barrier. Independent directories can omit it.
        let options = MultiprocessingOptions::new(1, 3).unwrap();
        assert_eq!(
            options.synchronize("key"),
            Err(CheckpointError::InvalidArgument {
                message: "3 processes that share a primary process need a barrier".to_string(),
            }),
        );
        let independent = options.with_primary_process(None).unwrap();
        assert_eq!(independent.synchronize("key"), Ok(()));

        // A configured barrier still applies to independent checkpoints.
        let barrier: Arc<dyn ProcessBarrier> = Arc::new(LocalProcessBarrier::new(3));
        let options = independent.with_barrier(barrier.clone()).with_barrier_timeout(Some(Duration::ZERO));
        assert!(Arc::ptr_eq(options.barrier().unwrap(), &barrier));
        assert_eq!(options.barrier_timeout(), Some(Duration::ZERO));
        assert_eq!(
            options.synchronize("key"),
            Err(CheckpointError::Barrier {
                key: "key".to_string(),
                message: "timed out after 1 of 3 participants arrived".to_string(),
            }),
        );
    }

    #[test]
    fn test_multiprocessing_options_default() {
        let options = MultiprocessingOptions::default();
        assert_eq!((options.process_index(), options.process_count(), options.primary_process()), (0, 1, Some(0)));
        assert!(options.is_primary());
        assert!(options.barrier().is_none());
        assert_eq!(options.barrier_timeout(), None);
        assert_eq!(options.synchronize("key"), Ok(()));
    }
}
