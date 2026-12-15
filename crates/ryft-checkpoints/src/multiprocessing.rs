//! Coordinating several processes that save a checkpoint together.
//!
//! Every process calls the same checkpointing functions for the same steps and agrees on a shared destination.
//! [`save_checkpointables`](crate::saving::save_checkpointables) uses the [`MultiprocessingOptions`] in its
//! [`Context`](crate::contexts::Context) to identify the primary process and synchronize at each [`ProcessBarrier`].
//! Barrier keys include the destination path.
//!
//! ```text
//!   barrier `save_start`
//!   primary: handle an existing destination, remove a stale temporary directory, and create the directories
//!   barrier `directory_created`
//!   every process: `CheckpointableSaver::save` of every checkpointable into the same directories
//!   barrier `write_complete`
//!   primary: write the step metadata and finalize (rename or commit file)
//!   barrier `commit_complete`
//!   primary: call `CheckpointableHandler::finalize` of every checkpointable
//! ```
//!
//! [`CheckpointableSaver::save`](crate::handlers::CheckpointableSaver::save) receives the role of the calling process.
//! By default, only the primary writes the values and metadata. With `XlaLeafHandler`, each distinct tile has one
//! writer. Processes agree on the format options, parameter order, shard assignments, and writing strategy before
//! filling the final files. They write disjoint ranges directly on shared file systems. On object stores, a process
//! can write a Zarr array's chunks directly when each chunk belongs to one tile. For other arrays the processes
//! stage tiles during preparation and stream them into the final files. The primary removes the temporary files
//! after every writer finishes. Loading is independent of this protocol. Each process reads the ranges that its
//! devices need.
//!
//! A [`training::Checkpointer`](crate::training::Checkpointer) evaluates its save policy independently in each process.
//! When processes save together, each waits for the previous asynchronous save before deciding whether to start the
//! next one. The default policy then agrees across processes. The primary process does not broadcast its decision.
//! Custom policies must also agree (e.g., [`FixedIntervalPolicy`](crate::training::FixedIntervalPolicy) uses only the
//! step). A local clock or [`PreemptionSignal`](crate::training::PreemptionSignal) can differ between processes.
//! Skipping a step on only some processes leaves the others waiting at a barrier.
//!
//! Set a timeout for production barriers. If one process fails before reaching a barrier, the others wait until the
//! timeout expires. End the job after a failed save because the processes may have completed different numbers of
//! rounds and cannot safely retry.

use std::collections::HashMap;
use std::fmt::{Debug, Formatter};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::CheckpointError;

// TODO(eaplatanios): Review this module.

/// Barrier across the processes that save one checkpoint together. Implementations typically wrap the barrier of a
/// distributed runtime (e.g., the key value store of a coordination service).
pub trait ProcessBarrier: Debug + Send + Sync {
    /// Returns once every participating process has called this function with the same `key`, or fails when `timeout`
    /// passes first.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::Barrier`] if the barrier times out or fails.
    fn wait(&self, key: &str, timeout: Option<Duration>) -> Result<(), CheckpointError>;
}

/// [`ProcessBarrier`] for a fixed number of participants within one process (e.g., threads that play the role of
/// processes in tests). Each key is reusable, because every completed round of a key starts a new one.
pub struct LocalProcessBarrier {
    /// Number of participants that every round waits for.
    participant_count: usize,

    /// Round state of every key that has been used.
    rounds: Mutex<HashMap<String, LocalBarrierRound>>,

    /// Condition that participants wait on until their round completes.
    condition: Condvar,
}

impl LocalProcessBarrier {
    /// Creates a new [`LocalProcessBarrier`] for `participant_count` participants.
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

        // A later round may have started by the time a waiter reacquires the lock.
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
                // A participant that timed out must not count towards a later attempt on this key.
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

/// Role of this process among the processes saving a checkpoint. The default describes a single process that acts as
/// its own primary and needs no barrier.
#[derive(Clone)]
pub struct MultiprocessingOptions {
    /// Index of this process.
    process_index: usize,

    /// Number of processes.
    process_count: usize,

    /// Index of the primary process, or [`None`] if every process acts as the primary process.
    primary_process: Option<usize>,

    /// Barrier required when several processes save one shared checkpoint.
    barrier: Option<Arc<dyn ProcessBarrier>>,

    /// Timeout of every barrier, if any.
    barrier_timeout: Option<Duration>,
}

impl MultiprocessingOptions {
    /// Creates new [`MultiprocessingOptions`] for the process `process_index` of `process_count` processes, with
    /// process 0 as the primary process, without a barrier, and without a barrier timeout.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidArgument`] if `process_index` is not smaller than `process_count`.
    pub fn new(process_index: usize, process_count: usize) -> Result<Self, CheckpointError> {
        if process_index >= process_count {
            return Err(CheckpointError::InvalidArgument {
                message: format!("process index {process_index} is not smaller than the process count {process_count}"),
            });
        }
        Ok(Self { process_index, process_count, primary_process: Some(0), barrier: None, barrier_timeout: None })
    }

    /// Returns these options with `primary_process` as the primary process, or with every process acting as the primary
    /// process when it is [`None`]. Without a primary process every process creates, finalizes, and deletes checkpoint
    /// directories, so every process must then save to a directory of its own (e.g., on its local disk).
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidArgument`] if `primary_process` is not smaller than the process count.
    pub fn with_primary_process(mut self, primary_process: Option<usize>) -> Result<Self, CheckpointError> {
        if let Some(primary_process) = primary_process
            && primary_process >= self.process_count
        {
            return Err(CheckpointError::InvalidArgument {
                message: format!(
                    "primary process {primary_process} is not smaller than the process count {}",
                    self.process_count,
                ),
            });
        }
        self.primary_process = primary_process;
        Ok(self)
    }

    /// Returns these options with `barrier` synchronizing the processes.
    #[inline]
    pub fn with_barrier(mut self, barrier: Arc<dyn ProcessBarrier>) -> Self {
        self.barrier = Some(barrier);
        self
    }

    /// Returns these options with `barrier_timeout` as the timeout of every barrier.
    #[inline]
    pub fn with_barrier_timeout(mut self, barrier_timeout: Option<Duration>) -> Self {
        self.barrier_timeout = barrier_timeout;
        self
    }

    /// Returns the index of this process.
    #[inline]
    pub fn process_index(&self) -> usize {
        self.process_index
    }

    /// Returns the number of processes.
    #[inline]
    pub fn process_count(&self) -> usize {
        self.process_count
    }

    /// Returns the index of the primary process, or [`None`] if every process acts as the primary process.
    #[inline]
    pub fn primary_process(&self) -> Option<usize> {
        self.primary_process
    }

    /// Returns the barrier across the processes, if any.
    #[inline]
    pub fn barrier(&self) -> Option<&Arc<dyn ProcessBarrier>> {
        self.barrier.as_ref()
    }

    /// Returns the timeout of every barrier, if any.
    #[inline]
    pub fn barrier_timeout(&self) -> Option<Duration> {
        self.barrier_timeout
    }

    /// Returns `true` if this process is the primary process or if every process acts as the primary process.
    #[inline]
    pub fn is_primary(&self) -> bool {
        self.primary_process.is_none_or(|primary_process| primary_process == self.process_index)
    }

    /// Waits at the barrier with `key` if there is a barrier, and returns immediately otherwise.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`ProcessBarrier::wait`], and [`CheckpointError::InvalidArgument`] if several processes
    /// share a primary process without a barrier, because the other processes could then not tell when the primary
    /// process has finalized the checkpoint.
    pub(crate) fn synchronize(&self, key: &str) -> Result<(), CheckpointError> {
        match &self.barrier {
            Some(barrier) => barrier.wait(key, self.barrier_timeout),
            None if self.process_count > 1 && self.primary_process.is_some() => Err(CheckpointError::InvalidArgument {
                message: format!(
                    "{} processes that share a primary process need a barrier to save a checkpoint together",
                    self.process_count,
                ),
            }),
            None => Ok(()),
        }
    }
}

impl Default for MultiprocessingOptions {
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

/// State of the current round of one key of a [`LocalProcessBarrier`].
#[derive(Default)]
struct LocalBarrierRound {
    /// Number of participants that have arrived in the current round.
    arrived: usize,

    /// Number of completed rounds.
    generation: u64,
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn test_local_process_barrier_wait() {
        let barrier = Arc::new(LocalProcessBarrier::new(3));
        assert_eq!(barrier.participant_count(), 3);

        // Every participant returns once all of them have arrived, and the key can be reused for another round.
        for _ in 0..2 {
            let threads = (0..3)
                .map(|_| {
                    let barrier = barrier.clone();
                    std::thread::spawn(move || barrier.wait("round", Some(Duration::from_secs(60))))
                })
                .collect::<Vec<_>>();
            for thread in threads {
                assert_eq!(thread.join().unwrap(), Ok(()));
            }
        }
    }

    #[test]
    fn test_local_process_barrier_wait_timeout() {
        let barrier = LocalProcessBarrier::new(2);

        // The participant that timed out does not count towards the next round.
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
        let options = MultiprocessingOptions::default();
        assert_eq!((options.process_index(), options.process_count(), options.primary_process()), (0, 1, Some(0)));
        assert!(options.is_primary());
        assert!(options.barrier().is_none());
        assert_eq!(options.synchronize("key"), Ok(()));

        let barrier: Arc<dyn ProcessBarrier> = Arc::new(LocalProcessBarrier::new(1));
        let options = MultiprocessingOptions::new(1, 3)
            .unwrap()
            .with_barrier(barrier)
            .with_barrier_timeout(Some(Duration::from_secs(1)));
        assert!(!options.is_primary());
        assert_eq!(options.barrier_timeout(), Some(Duration::from_secs(1)));
        assert_eq!(options.synchronize("key"), Ok(()));
        assert!(options.clone().with_primary_process(Some(1)).unwrap().is_primary());
        assert!(options.clone().with_primary_process(None).unwrap().is_primary());

        // Several processes that share a primary process cannot save together without a barrier.
        let options_without_barrier = MultiprocessingOptions::new(1, 3).unwrap();
        assert_eq!(
            options_without_barrier.synchronize("key"),
            Err(CheckpointError::InvalidArgument {
                message: "3 processes that share a primary process need a barrier to save a checkpoint together"
                    .to_string(),
            }),
        );
        assert_eq!(options_without_barrier.with_primary_process(None).unwrap().synchronize("key"), Ok(()));

        assert_eq!(
            MultiprocessingOptions::new(3, 3).map(|_| ()),
            Err(CheckpointError::InvalidArgument {
                message: "process index 3 is not smaller than the process count 3".to_string(),
            }),
        );
        assert_eq!(
            options.with_primary_process(Some(5)).map(|_| ()),
            Err(CheckpointError::InvalidArgument {
                message: "primary process 5 is not smaller than the process count 3".to_string(),
            }),
        );
    }
}
