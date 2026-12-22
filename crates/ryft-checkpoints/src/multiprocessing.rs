//! Coordinate processes writing one checkpoint to shared storage.
//!
//! Every participant calls [`Context::save_checkpointables`](crate::Context::save_checkpointables) for the
//! same steps, with the same destination and checkpointables in the same order. Give each process its own
//! index in [`MultiprocessingOptions`] and configure the same primary process and [`ProcessBarrier`] in each
//! [`Context`](crate::Context). The primary creates the directory and publishes the checkpoint when all writers finish.
//!
//! By default, every process participates. If a [subset](MultiprocessingOptions::with_participants) holds a complete
//! copy of the data, only those processes need to call save. Keep the original process indices and process count so
//! each writer can identify its devices and restore its own data loader. Use a new [attempt
//! identifier](MultiprocessingOptions::with_attempt_id) when changing the set of writers.
//!
//! # What Each Process Waits For
//!
//! A shared [`Checkpointer`](crate::Checkpointer) exchanges proposals even on steps it skips. All writers call save
//! with the same step. The primary combines preemption notices and evaluates the policy once, using its own clock.
//! Calling [`Checkpointer::should_save`](crate::Checkpointer::should_save) on just one process and skipping the save
//! there could leave the others waiting for a proposal.
//!
//! The primary prepares the destination only after all participants agree on process identities, entry order and
//! publication options. Each phase reports failures before the next one begins. A writer can cancel up to the final
//! vote to publish. Once all writers vote to proceed, the primary publishes and runs the finalization hooks. The other
//! processes wait for the result so they can report hook failures too.
//!
//! [`CheckpointableSaver::save`](crate::CheckpointableSaver::save) receives the calling process's
//! role. For a [replicated value](crate::StatefulHandler::Replicated), only the primary writes.
//! For [per-process state](crate::StatefulHandler::PerProcess), each process writes to its own subdirectory.
//! Use the same process count and assign each process the same data shard when restoring that state.
//!
//! # Writing Distributed Arrays
//!
//! With the `xla` feature, `XlaArrayHandler` assigns each range to one writer. The participants must cover every tile.
//! They agree on format options, parameter order and shard assignments before filling the final files. Shared file
//! systems allow direct writes to disjoint ranges in safetensors files and plain Zarr chunks. Object stores,
//! compression and indexed shards need one writer per object. A process can stream its tiles directly if each tile
//! covers whole objects in write order. Otherwise, all processes stage their tiles for that array and the primary
//! removes the temporary files after every writer finishes.
//!
//! Ordinary loads need no barriers. Each process reads the ranges its devices need. With the `xla` feature,
//! `Context::load_and_broadcast` uses the same participants and barrier to share reads of replicated slices.
//!
//! # Restarting a Shared Job
//!
//! A [barrier timeout](MultiprocessingOptions::with_barrier_timeout) bounds each wait if a writer disappears. Once an
//! exchange fails, all clones of the same [`MultiprocessingOptions`] return that error on further exchanges. A writer
//! that times out cannot tell which peers are still writing. Stop all writers, choose a fresh [attempt
//! identifier](MultiprocessingOptions::with_attempt_id) on all processes and reopen the checkpointer. It discovers
//! finalized steps even if the primary failed after publication. Clean up unfinished saves only when the old writers
//! can no longer access the destination.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt::{Debug, Formatter};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};

use crate::CheckpointError;
use crate::statistics::StatisticsRecorder;

/// Allow large writes enough time to finish while still bounding each wait if a participant disappears.
pub(crate) const DEFAULT_BARRIER_TIMEOUT: Duration = Duration::from_secs(24 * 60 * 60);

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

    /// Contributes one value and returns the values for this round of `key` in ascending order of global process index.
    ///
    /// Wait only for [`MultiprocessingOptions::participants`]. Each contributes once, at its
    /// [position](MultiprocessingOptions::participant_index) in the result. Use a separate round for each reuse of the
    /// key, even when a previous wait timed out. Sharing a checkpoint across processes requires an implementation of
    /// this function.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::Barrier`] on timeout or if the transport cannot exchange values.
    fn exchange(
        &self,
        key: &str,
        processes: &MultiprocessingOptions,
        value: &[u8],
        timeout: Option<Duration>,
    ) -> Result<Vec<Vec<u8>>, CheckpointError> {
        let _ = (processes, value, timeout);
        Err(CheckpointError::Barrier {
            key: key.to_string(),
            message: "the barrier cannot exchange values for a shared checkpoint".to_string(),
        })
    }
}

/// A [`ProcessBarrier`] for a fixed number of threads in one process. Use it to test a shared save with one thread
/// standing in for each process.
///
/// The last arrival releases the other threads waiting on that key and starts the next round. A thread that times out
/// withdraws its own arrival. Other threads keep waiting. Without a timeout, the wait can last indefinitely.
pub struct LocalProcessBarrier {
    /// Number of participants that every round waits for.
    participant_count: usize,

    /// Incomplete rounds indexed by key. The last arrival removes the round before waking its peers.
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

    /// Waits with an explicit participant index for an exchange or an anonymous slot for a plain barrier.
    fn arrive(
        &self,
        key: &str,
        participant_index: Option<usize>,
        value: &[u8],
        timeout: Option<Duration>,
    ) -> Result<Vec<Vec<u8>>, CheckpointError> {
        let start = Instant::now();

        let mut rounds = self.rounds.lock().expect("the process barrier lock was poisoned");
        let round = rounds.entry(key.to_string()).or_insert_with(|| LocalBarrierRound {
            values: vec![None; self.participant_count.max(1)],
            completed: Arc::default(),
        });

        let index = participant_index.unwrap_or_else(|| round.values.iter().position(Option::is_none).unwrap());
        let Some(slot @ None) = round.values.get_mut(index) else {
            if round.values.iter().all(Option::is_none) {
                rounds.remove(key);
            }

            return Err(CheckpointError::Barrier {
                key: key.to_string(),
                message: format!("invalid or duplicate participant index {index}"),
            });
        };

        *slot = Some(value.to_vec());

        // Keep this round's result alive independently of the map. A fast peer may already be in the next round
        // when a waiter wakes up.
        let completed = round.completed.clone();
        if round.values.iter().all(Option::is_some) {
            let values = rounds.remove(key).unwrap().values.into_iter().map(Option::unwrap).collect();
            completed.set(values).unwrap();
            self.condition.notify_all();
        }

        while completed.get().is_none() {
            let Some(timeout) = timeout else {
                rounds = self.condition.wait(rounds).expect("the process barrier lock was poisoned");
                continue;
            };

            let remaining = timeout.saturating_sub(start.elapsed());
            if remaining.is_zero() {
                let round = rounds.get_mut(key).unwrap();
                let arrived = round.values.iter().flatten().count();
                round.values[index] = None;
                if arrived == 1 {
                    rounds.remove(key);
                }

                return Err(CheckpointError::Barrier {
                    key: key.to_string(),
                    message: format!("timed out after {} of {} participants arrived", arrived, self.participant_count),
                });
            }

            rounds = self.condition.wait_timeout(rounds, remaining).expect("the process barrier lock was poisoned").0;
        }

        // Release the barrier lock so other participants can proceed while we copy the completed values.
        drop(rounds);

        Ok(completed.get().unwrap().clone())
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
    #[inline]
    fn wait(&self, key: &str, timeout: Option<Duration>) -> Result<(), CheckpointError> {
        self.arrive(key, None, &[], timeout).map(|_| ())
    }

    #[inline]
    fn exchange(
        &self,
        key: &str,
        processes: &MultiprocessingOptions,
        value: &[u8],
        timeout: Option<Duration>,
    ) -> Result<Vec<Vec<u8>>, CheckpointError> {
        if self.participant_count != processes.participant_count() {
            return Err(CheckpointError::Barrier {
                key: key.to_string(),
                message: format!(
                    "the barrier expects {} participants but the checkpoint has {}",
                    self.participant_count,
                    processes.participant_count(),
                ),
            });
        }
        self.arrive(key, Some(processes.participant_index()), value, timeout)
    }
}

/// Identifies this process and controls how it coordinates a save with its peers.
///
/// The default is one process acting as its own primary, with no barrier. To share a checkpoint, give every process
/// a distinct index and supply a [barrier](Self::with_barrier). For separate checkpoints on local disks, set
/// [`Self::with_primary_process`] to `None` so each process publishes its own checkpoint.
///
/// Reuse these options across steps in the same [attempt](Self::with_attempt_id). Each operation records its own
/// [barrier time](crate::CheckpointStatistics::barrier_time), while a failed exchange interrupts the entire attempt.
#[derive(Clone)]
pub struct MultiprocessingOptions {
    /// Zero-based index of this process.
    process_index: usize,

    /// Total number of processes, including those that do not participate.
    process_count: usize,

    /// Process responsible for the directory, or `None` when each process manages its own.
    primary_process: Option<usize>,

    /// Sorted global process indices. `None` includes every process without allocating a list.
    participants: Option<Arc<[usize]>>,

    /// Barrier required when several processes save one shared checkpoint.
    barrier: Option<Arc<dyn ProcessBarrier>>,

    /// Overrides the timeout for every round in this attempt.
    barrier_timeout: Option<Duration>,

    /// Namespace shared by all processes in one attempt, including its background workers.
    attempt_id: String,

    /// Shared by clones of a distributed attempt. A failed transport leaves the round uncertain for every worker.
    interruption: Option<Arc<OnceLock<CheckpointError>>>,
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
        Ok(Self {
            process_index,
            process_count,
            interruption: (process_count > 1).then(Arc::default),
            ..Self::default()
        })
    }

    /// Selects the process that creates, publishes and deletes the checkpoint directory. With `None`, each process
    /// takes on those duties and must save to its own directory (e.g., on local disk). Independent writers ignore any
    /// configured barrier so one writer can skip a step or fail without stranding its peers. If you need all local
    /// copies to succeed, coordinate the results in the caller.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidArgument`] if the supplied process does not participate.
    pub fn with_primary_process(mut self, primary_process: Option<usize>) -> Result<Self, CheckpointError> {
        if let Some(primary) = primary_process {
            if primary >= self.process_count {
                return Err(CheckpointError::InvalidArgument {
                    message: format!(
                        "primary process {primary} is not smaller than the process count {}",
                        self.process_count,
                    ),
                });
            }

            if !self.is_participant(primary) {
                return Err(CheckpointError::InvalidArgument {
                    message: format!("primary process {primary} must participate in the checkpoint"),
                });
            }
        }

        self.primary_process = primary_process;
        Ok(self)
    }

    /// Selects the processes that save this checkpoint. The default includes all processes. Only the selected processes
    /// call save, and each supplies the same set of global indices in any order. If process 0 does not participate,
    /// [choose a primary](Self::with_primary_process) before selecting the participants. Both setters validate that the
    /// selected primary participates.
    ///
    /// Keep the original [process count](Self::process_count) even when only one process saves. For example, process 3
    /// of 4 keeps its [data loader](crate::StatefulHandler::PerProcess) under `process-3-of-4` when processes 1 and 3
    /// save together. A [local barrier](LocalProcessBarrier) for this example waits for two participants.
    ///
    /// ```rust
    /// # use ryft_checkpoints::MultiprocessingOptions;
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let processes = MultiprocessingOptions::new(3, 4)?
    ///     .with_primary_process(Some(3))?
    ///     .with_participants([1, 3])?;
    /// assert_eq!(processes.process_index(), 3);
    /// assert_eq!(processes.participant_index(), 1);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::InvalidArgument`] for duplicate or out-of-range indices or if the set omits this
    /// process or the designated primary.
    pub fn with_participants(mut self, participants: impl IntoIterator<Item = usize>) -> Result<Self, CheckpointError> {
        let mut participants = participants.into_iter().collect::<Vec<_>>();
        participants.sort_unstable();
        for (position, &index) in participants.iter().enumerate() {
            validate_process_index(index, self.process_count)?;
            if position > 0 && participants[position - 1] == index {
                return Err(CheckpointError::InvalidArgument {
                    message: format!("process {index} appears more than once in the checkpoint participants"),
                });
            }
        }

        self.participants = (participants.len() != self.process_count).then(|| participants.into());
        if !self.is_participant(self.process_index) {
            return Err(CheckpointError::InvalidArgument {
                message: format!("process {} is missing from the checkpoint participants", self.process_index),
            });
        }

        let primary = self.primary_process;
        self.with_primary_process(primary)
    }

    /// Uses `barrier` to synchronize the participants in a shared save. A process saving
    /// [independently](Self::with_primary_process) or as the only participant in a larger group skips the barrier.
    /// A single-process runtime can still supply a barrier to observe each phase.
    pub fn with_barrier(mut self, barrier: Arc<dyn ProcessBarrier>) -> Self {
        self.barrier = Some(barrier);
        self
    }

    /// Sets a separate time limit for each wait or exchange. With `None`, each round can take up to 24 hours.
    pub fn with_barrier_timeout(mut self, barrier_timeout: Option<Duration>) -> Self {
        self.barrier_timeout = barrier_timeout;
        self
    }

    /// Names the attempt in all barrier keys. Use the same value on every process and a new value when restarting
    /// against a coordination service that may still hold earlier announcements. The default is an empty identifier.
    /// After a failed exchange, changing the identifier allows this process to start a fresh round.
    pub fn with_attempt_id(mut self, attempt_id: impl Into<String>) -> Self {
        let attempt_id = attempt_id.into();
        if self.attempt_id != attempt_id {
            self.attempt_id = attempt_id;
            self.interruption = (self.process_count > 1).then(Arc::default);
        }
        self
    }

    /// Returns this process's global zero-based index, independent of the selected participants.
    #[inline]
    pub fn process_index(&self) -> usize {
        self.process_index
    }

    /// Returns the total number of processes, including those that do not participate.
    #[inline]
    pub fn process_count(&self) -> usize {
        self.process_count
    }

    /// Returns the primary process's index, or `None` when each process manages its own directory.
    #[inline]
    pub fn primary_process(&self) -> Option<usize> {
        self.primary_process
    }

    /// Returns the global indices of the selected processes in ascending order.
    #[inline]
    pub fn participants(&self) -> impl ExactSizeIterator<Item = usize> + Clone {
        (0..self.participant_count()).map(|index| self.participants.as_ref().map_or(index, |indices| indices[index]))
    }

    /// Returns this process's zero-based position in [`Self::participants`]. Use this position to index the result of
    /// [`ProcessBarrier::exchange`]. Use [`Self::process_index`] to identify a process's devices or data.
    #[inline]
    pub fn participant_index(&self) -> usize {
        self.participant_position(self.process_index).unwrap()
    }

    /// Returns the number of processes that take part in each round.
    #[inline]
    pub fn participant_count(&self) -> usize {
        self.participants.as_ref().map_or(self.process_count, |indices| indices.len())
    }

    /// Returns whether the process with the global index `process_index` participates in this checkpoint.
    #[inline]
    pub fn is_participant(&self, process_index: usize) -> bool {
        self.participant_position(process_index).is_some()
    }

    /// Returns the configured [`ProcessBarrier`], if any.
    #[inline]
    pub fn barrier(&self) -> Option<&Arc<dyn ProcessBarrier>> {
        self.barrier.as_ref()
    }

    /// Returns the configured time limit or `None` for the [default](Self::with_barrier_timeout).
    #[inline]
    pub fn barrier_timeout(&self) -> Option<Duration> {
        self.barrier_timeout
    }

    /// Returns the identifier that separates this attempt's announcements from older ones.
    #[inline]
    pub fn attempt_id(&self) -> &str {
        &self.attempt_id
    }

    /// Returns `true` if this process manages the directory, including when every process acts as its own primary.
    #[inline]
    pub fn is_primary(&self) -> bool {
        self.primary_process.is_none_or(|primary_process| primary_process == self.process_index)
    }

    /// Returns whether this process needs its peers to publish a checkpoint.
    #[inline]
    pub(crate) fn is_shared(&self) -> bool {
        self.participant_count() > 1 && self.primary_process.is_some()
    }

    /// Returns the position of the primary's contribution to a shared exchange.
    #[inline]
    pub(crate) fn primary_participant_index(&self) -> usize {
        self.participant_position(self.primary_process.unwrap()).unwrap()
    }

    /// Returns the first transport error when it is no longer safe to start another round in this attempt.
    pub(crate) fn interruption(&self) -> Option<&CheckpointError> {
        self.interruption.as_ref()?.get()
    }

    /// Checks that processes sharing a primary can synchronize before any of them modifies shared storage.
    pub(crate) fn validate_barrier(&self) -> Result<(), CheckpointError> {
        if self.is_shared() && self.barrier.is_none() {
            return Err(CheckpointError::InvalidArgument {
                message: format!("{} processes that share a primary process need a barrier", self.participant_count()),
            });
        }
        Ok(())
    }

    /// Waits on `key` with the configured timeout. The `recorder` tracks how long this operation waits.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`ProcessBarrier::wait`] or [`ProcessBarrier::exchange`]. Returns
    /// [`CheckpointError::InvalidArgument`] if multiple processes share a primary without a barrier.
    pub(crate) fn synchronize(&self, key: &str, recorder: &StatisticsRecorder) -> Result<(), CheckpointError> {
        if self.is_shared() {
            return self.exchange(key, &[], recorder).map(|_| ());
        }

        if self.process_count == 1
            && self.primary_process.is_some()
            && let Some(barrier) = &self.barrier
        {
            let start = Instant::now();
            let timeout = self.barrier_timeout.unwrap_or(DEFAULT_BARRIER_TIMEOUT);
            let result = barrier.wait(&self.attempt_key(key), Some(timeout));
            recorder.record_barrier(start.elapsed());
            result?;
        }

        Ok(())
    }

    /// Exchanges a phase's contributions, checking that every writer agrees on the process count, subset and primary.
    pub(crate) fn exchange(
        &self,
        key: &str,
        value: &[u8],
        recorder: &StatisticsRecorder,
    ) -> Result<Vec<Vec<u8>>, CheckpointError> {
        if !self.is_shared() {
            return Ok(vec![value.to_vec()]);
        }

        self.validate_barrier()?;

        if let Some(error) = self.interruption() {
            return Err(error.clone());
        }

        let barrier = self.barrier.as_ref().unwrap();

        // Keep the header a fixed size even when thousands of processes share the same checkpoint.
        let mut header = Sha256::new();
        header.update((self.process_count as u64).to_le_bytes());
        header.update((self.primary_process.unwrap() as u64).to_le_bytes());
        if let Some(participants) = &self.participants {
            for &process in participants.iter() {
                header.update((process as u64).to_le_bytes());
            }
        }
        let header = header.finalize();

        let mut contribution = header.to_vec();
        contribution.extend_from_slice(value);

        let start = Instant::now();
        let timeout = self.barrier_timeout.unwrap_or(DEFAULT_BARRIER_TIMEOUT);
        let result = barrier.exchange(&self.attempt_key(key), self, &contribution, Some(timeout));

        recorder.record_barrier(start.elapsed());

        let interruption = self.interruption.as_ref().unwrap();
        let mut contributions = result.map_err(|error| interruption.get_or_init(|| error).clone())?;
        if contributions.len() != self.participant_count()
            || contributions[self.participant_index()] != contribution
            || contributions.iter().any(|bytes| !bytes.starts_with(&header))
        {
            let error = CheckpointError::Barrier {
                key: key.to_string(),
                message: "writers disagree on the participants or primary process".to_string(),
            };

            return Err(interruption.get_or_init(|| error).clone());
        }

        for bytes in &mut contributions {
            bytes.drain(..header.len());
        }

        Ok(contributions)
    }

    /// Reports local failure before returning so no peer starts the next phase alone. Keep the originating error on the
    /// writer that raised it and report the writer's index and diagnostic to its peers.
    pub(crate) fn agree<T>(
        &self,
        key: &str,
        result: Result<T, CheckpointError>,
        recorder: &StatisticsRecorder,
    ) -> Result<T, CheckpointError> {
        if !self.is_shared() {
            let value = result?;
            self.synchronize(key, recorder)?;
            return Ok(value);
        }

        if self.interruption().is_some() && result.is_err() {
            return result;
        }

        // Empty means success. Mark cancellations and errors explicitly so even an empty diagnostic blocks publication.
        let status = match &result {
            Ok(_) => Vec::new(),
            Err(CheckpointError::Canceled) => vec![0],
            Err(error) => {
                let mut bytes = vec![1];
                bytes.extend_from_slice(error.to_string().as_bytes());
                bytes
            }
        };

        let contributions = self.exchange(key, &status, recorder);
        let value = match result {
            Ok(value) => value,
            Err(error) => return Err(error.with_recovery(contributions.map(|_| ()))),
        };

        if let Some((index, bytes)) = self.participants().zip(contributions?).find(|(_, bytes)| !bytes.is_empty()) {
            if bytes == [0] {
                return Err(CheckpointError::Canceled);
            }

            return Err(CheckpointError::Barrier {
                key: key.to_string(),
                message: format!("process {} failed: {}", index, String::from_utf8_lossy(&bytes[1..])),
            });
        }

        Ok(value)
    }

    /// Maps a stable process identity to a slot in a collective result.
    fn participant_position(&self, process_index: usize) -> Option<usize> {
        match &self.participants {
            Some(indices) => indices.binary_search(&process_index).ok(),
            None => (process_index < self.process_count).then_some(process_index),
        }
    }

    /// Scopes a phase and destination to the current attempt. Prefix the length to keep arbitrary names unambiguous.
    fn attempt_key<'o>(&self, key: &'o str) -> Cow<'o, str> {
        if self.attempt_id.is_empty() {
            Cow::Borrowed(key)
        } else {
            Cow::Owned(format!("{}:{}:{}", self.attempt_id.len(), self.attempt_id, key))
        }
    }
}

impl Default for MultiprocessingOptions {
    #[inline]
    fn default() -> Self {
        Self {
            process_index: 0,
            process_count: 1,
            primary_process: Some(0),
            participants: None,
            barrier: None,
            barrier_timeout: None,
            attempt_id: String::new(),
            interruption: None,
        }
    }
}

impl Debug for MultiprocessingOptions {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        let mut options = formatter.debug_struct("MultiprocessingOptions");
        options
            .field("process_index", &self.process_index)
            .field("process_count", &self.process_count)
            .field("primary_process", &self.primary_process);
        if let Some(participants) = &self.participants {
            options.field("participants", participants);
        }
        options
            .field("barrier", &self.barrier)
            .field("barrier_timeout", &self.barrier_timeout)
            .field("attempt_id", &self.attempt_id)
            .finish()
    }
}

/// The in-flight contributions for one reusable [`LocalProcessBarrier`] key.
struct LocalBarrierRound {
    /// Each participant owns a slot until completion or timeout.
    values: Vec<Option<Vec<u8>>>,

    /// The last arrival publishes an ordered snapshot before releasing the waiters.
    completed: Arc<OnceLock<Vec<Vec<u8>>>>,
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

    use ryft_core::FileSystemError;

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
    fn test_local_process_barrier_exchange() {
        let barrier = LocalProcessBarrier::new(2);
        let timeout = Some(Duration::from_secs(10));
        thread::scope(|scope| {
            for index in [1, 3] {
                let barrier = &barrier;
                scope.spawn(move || {
                    let processes = MultiprocessingOptions::new(index, 4)
                        .unwrap()
                        .with_primary_process(Some(3))
                        .unwrap()
                        .with_participants([3, 1])
                        .unwrap();
                    let values = barrier.exchange("value", &processes, &[index as u8], timeout);
                    assert_eq!(values, Ok(vec![vec![1], vec![3]]));
                    assert_eq!(barrier.exchange("value", &processes, &[], timeout), Ok(vec![vec![], vec![]]));
                });
            }
        });

        assert!(barrier.rounds.lock().unwrap().is_empty());
        assert_eq!(
            barrier.exchange("value", &MultiprocessingOptions::new(2, 3).unwrap(), &[], timeout),
            Err(CheckpointError::Barrier {
                key: "value".to_string(),
                message: "the barrier expects 2 participants but the checkpoint has 3".to_string(),
            }),
        );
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
    fn test_multiprocessing_options_with_participants() {
        let options = MultiprocessingOptions::new(3, 4).unwrap();
        let subset = options.clone().with_participants([3, 0]).unwrap();
        assert_eq!((subset.process_index(), subset.process_count()), (3, 4));
        assert_eq!(subset.primary_participant_index(), 0);
        assert!(matches!(
            subset.with_primary_process(Some(1)),
            Err(CheckpointError::InvalidArgument { message })
                if message == "primary process 1 must participate in the checkpoint",
        ));

        // A single writer needs no barrier, even if it belongs to a larger runtime.
        let primary = options.with_primary_process(Some(3)).unwrap().with_participants([3]).unwrap();
        assert!(primary.is_primary());
        assert!(!primary.is_shared());
        assert_eq!(primary.validate_barrier(), Ok(()));
    }

    #[test]
    fn test_multiprocessing_options_with_participants_invalid() {
        let options = MultiprocessingOptions::new(2, 3).unwrap();
        assert!(matches!(
            options.clone().with_participants([0, 2, 2]),
            Err(CheckpointError::InvalidArgument { message })
                if message == "process 2 appears more than once in the checkpoint participants",
        ));
        assert!(matches!(
            options.clone().with_participants([0, 2, 3]),
            Err(CheckpointError::InvalidArgument { message })
                if message == "process index 3 is not smaller than the process count 3",
        ));
        assert!(matches!(
            options.clone().with_participants([0]),
            Err(CheckpointError::InvalidArgument { message })
                if message == "process 2 is missing from the checkpoint participants",
        ));
        assert!(matches!(
            options.with_participants([1, 2]),
            Err(CheckpointError::InvalidArgument { message })
                if message == "primary process 0 must participate in the checkpoint",
        ));
    }

    #[test]
    fn test_multiprocessing_options_with_barrier() {
        let barrier: Arc<dyn ProcessBarrier> = Arc::new(LocalProcessBarrier::new(3));
        let options = MultiprocessingOptions::new(1, 3).unwrap().with_barrier(barrier.clone());
        assert!(Arc::ptr_eq(options.barrier().unwrap(), &barrier));
    }

    #[test]
    fn test_multiprocessing_options_with_barrier_timeout() {
        #[derive(Debug)]
        struct ExpectedTimeout(Duration);

        impl ProcessBarrier for ExpectedTimeout {
            fn wait(&self, key: &str, timeout: Option<Duration>) -> Result<(), CheckpointError> {
                assert_eq!(key, "phase");
                assert_eq!(timeout, Some(self.0));
                Ok(())
            }
        }

        let recorder = StatisticsRecorder::disabled();
        let options =
            MultiprocessingOptions::default().with_barrier(Arc::new(ExpectedTimeout(DEFAULT_BARRIER_TIMEOUT)));
        assert_eq!(options.synchronize("phase", &recorder), Ok(()));

        let options = options
            .with_barrier(Arc::new(ExpectedTimeout(Duration::ZERO)))
            .with_barrier_timeout(Some(Duration::ZERO));
        assert_eq!(options.barrier_timeout(), Some(Duration::ZERO));
        assert_eq!(options.synchronize("phase", &recorder), Ok(()));
    }

    #[test]
    fn test_multiprocessing_options_with_attempt_id() {
        let options = MultiprocessingOptions::default().with_attempt_id("second:run");
        assert_eq!(options.attempt_id(), "second:run");
        assert_eq!(options.attempt_key("vote"), "10:second:run:vote");
        assert_eq!(MultiprocessingOptions::default().attempt_id(), "");
    }

    #[test]
    fn test_multiprocessing_options_participants() {
        let options = MultiprocessingOptions::new(0, 4).unwrap();
        let subset = options.clone().with_participants([3, 0, 1]).unwrap();
        assert_eq!(options.participants().collect::<Vec<_>>(), [0, 1, 2, 3]);
        assert_eq!(subset.participants().collect::<Vec<_>>(), [0, 1, 3]);
    }

    #[test]
    fn test_multiprocessing_options_participant_index() {
        let options = MultiprocessingOptions::new(3, 4).unwrap().with_primary_process(Some(3)).unwrap();
        assert_eq!(options.participant_index(), 3);
        assert_eq!(options.clone().with_participants([3, 1]).unwrap().participant_index(), 1);
        assert_eq!(options.with_participants([3]).unwrap().participant_index(), 0);
    }

    #[test]
    fn test_multiprocessing_options_participant_count() {
        let options = MultiprocessingOptions::new(0, 4).unwrap();
        assert_eq!(options.participant_count(), 4);
        assert_eq!(options.with_participants([0, 2]).unwrap().participant_count(), 2);
    }

    #[test]
    fn test_multiprocessing_options_is_participant() {
        let options = MultiprocessingOptions::new(0, 4).unwrap();
        assert!(!options.is_participant(4));
        let subset = options.with_participants([0, 3]).unwrap();
        assert!(subset.is_participant(3));
        assert!(!subset.is_participant(1));
    }

    #[test]
    fn test_multiprocessing_options_synchronize() {
        let recorder = StatisticsRecorder::disabled();

        // A shared directory requires a barrier. Independent directories can omit it.
        let options = MultiprocessingOptions::new(1, 3).unwrap();
        assert_eq!(
            options.synchronize("key", &recorder),
            Err(CheckpointError::InvalidArgument {
                message: "3 processes that share a primary process need a barrier".to_string(),
            }),
        );
        let independent = options.with_primary_process(None).unwrap();
        assert_eq!(independent.synchronize("key", &recorder), Ok(()));

        // A single participant in a larger runtime never enters its runtime's barrier.
        let sole = MultiprocessingOptions::new(0, 3)
            .unwrap()
            .with_participants([0])
            .unwrap()
            .with_barrier(Arc::new(LocalProcessBarrier::new(3)))
            .with_barrier_timeout(Some(Duration::ZERO));
        assert_eq!(sole.synchronize("key", &recorder), Ok(()));
    }

    #[test]
    fn test_multiprocessing_options_exchange() {
        let recorder = StatisticsRecorder::disabled();
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        let [first, second] = [0, 1].map(|index| {
            MultiprocessingOptions::new(index, 2)
                .unwrap()
                .with_barrier(barrier.clone())
                .with_barrier_timeout(Some(Duration::from_secs(10)))
                .with_primary_process(Some(index))
                .unwrap()
        });
        let error = CheckpointError::Barrier {
            key: "vote".to_string(),
            message: "writers disagree on the participants or primary process".to_string(),
        };
        thread::scope(|scope| {
            let peer = scope.spawn(|| first.exchange("vote", b"step", &recorder));
            assert_eq!(second.exchange("vote", b"step", &recorder), Err(error.clone()));
            assert_eq!(peer.join().unwrap(), Err(error.clone()));
            assert_eq!(first.interruption(), Some(&error));
            assert_eq!(second.interruption(), Some(&error));
        });
    }

    #[test]
    fn test_multiprocessing_options_exchange_different_participants() {
        let recorder = StatisticsRecorder::disabled();
        let barrier = Arc::new(LocalProcessBarrier::new(2));

        // Both writers claim the same primary and fill distinct slots, but only one expects process 2.
        let [first, second] = [(0, [0, 1]), (2, [0, 2])].map(|(index, participants)| {
            MultiprocessingOptions::new(index, 3)
                .unwrap()
                .with_participants(participants)
                .unwrap()
                .with_barrier(barrier.clone())
                .with_barrier_timeout(Some(Duration::from_secs(10)))
        });
        let error = CheckpointError::Barrier {
            key: "vote".to_string(),
            message: "writers disagree on the participants or primary process".to_string(),
        };
        thread::scope(|scope| {
            let peer = scope.spawn(|| first.exchange("vote", b"step", &recorder));
            assert_eq!(second.exchange("vote", b"step", &recorder), Err(error.clone()));
            assert_eq!(peer.join().unwrap(), Err(error));
        });
    }

    #[test]
    fn test_multiprocessing_options_exchange_restart() {
        let recorder = StatisticsRecorder::disabled();
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        let first = MultiprocessingOptions::new(0, 2)
            .unwrap()
            .with_barrier(barrier.clone())
            .with_barrier_timeout(Some(Duration::ZERO));
        let worker = first.clone();
        let error = CheckpointError::Barrier {
            key: "write".to_string(),
            message: "timed out after 1 of 2 participants arrived".to_string(),
        };
        assert_eq!(worker.exchange("write", &[1], &recorder), Err(error.clone()));

        // The owner sees the worker's failed round. Changing the timeout cannot make it safe to reuse the attempt.
        let timeout = Some(Duration::from_secs(10));
        let first = first.with_barrier_timeout(timeout);
        assert_eq!(first.exchange("publish", &[], &recorder), Err(error));
        let first = first.with_attempt_id("new");
        let second = MultiprocessingOptions::new(1, 2)
            .unwrap()
            .with_barrier(barrier)
            .with_barrier_timeout(timeout)
            .with_attempt_id("new");
        thread::scope(|scope| {
            let peer = scope.spawn(|| first.exchange("write", &[2], &recorder));
            assert_eq!(second.exchange("write", &[3], &recorder), Ok(vec![vec![2], vec![3]]));
            assert_eq!(peer.join().unwrap(), Ok(vec![vec![2], vec![3]]));
        });
    }

    #[test]
    fn test_multiprocessing_options_agree() {
        let recorder = StatisticsRecorder::disabled();
        let barrier = Arc::new(LocalProcessBarrier::new(2));
        let [first, second] = [1, 3].map(|index| {
            MultiprocessingOptions::new(index, 4)
                .unwrap()
                .with_primary_process(Some(3))
                .unwrap()
                .with_participants([1, 3])
                .unwrap()
                .with_barrier(barrier.clone())
                .with_barrier_timeout(Some(Duration::from_secs(10)))
        });
        thread::scope(|scope| {
            let peer = scope.spawn(|| {
                let error = CheckpointError::FileSystem(FileSystemError::Io {
                    path: "model".to_string(),
                    message: "full".to_string(),
                });
                assert_eq!(first.agree::<()>("write", Err(error.clone()), &recorder), Err(error));
                assert_eq!(first.agree("cancel", Ok(()), &recorder), Err(CheckpointError::Canceled));
            });
            assert_eq!(
                second.agree("write", Ok(()), &recorder),
                Err(CheckpointError::Barrier {
                    key: "write".to_string(),
                    message: "process 1 failed: failed to access `model`: full".to_string(),
                }),
            );
            let canceled = second.agree::<()>("cancel", Err(CheckpointError::Canceled), &recorder);
            assert_eq!(canceled, Err(CheckpointError::Canceled));
            peer.join().unwrap();
        });
    }

    #[test]
    fn test_multiprocessing_options_default() {
        let options = MultiprocessingOptions::default();
        assert_eq!((options.process_index(), options.process_count(), options.primary_process()), (0, 1, Some(0)));
        assert!(options.is_primary());
        assert!(options.barrier().is_none());
        assert_eq!(options.barrier_timeout(), None);
        assert_eq!(options.synchronize("key", &StatisticsRecorder::disabled()), Ok(()));
    }

    #[test]
    fn test_multiprocessing_options_debug() {
        let options =
            MultiprocessingOptions::new(2, 3).unwrap().with_participants([2, 0]).unwrap().with_attempt_id("run");
        assert_eq!(
            format!("{options:?}"),
            "MultiprocessingOptions { process_index: 2, process_count: 3, primary_process: Some(0), \
             participants: [0, 2], barrier: None, barrier_timeout: None, attempt_id: \"run\" }",
        );
    }
}
