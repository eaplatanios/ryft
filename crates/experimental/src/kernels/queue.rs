//! Deterministic reference for independent tasks on a finite grid. One block represents one worker. Its elected
//! lane takes the old value of a relaxed GPU-scope fetch-add on a dedicated global `u32`. Each in-range ticket
//! names an initialized task and its exclusive output slot. An out-of-range ticket terminates the whole block.
//!
//! The counter orders claims only. Inputs are ready before launch, scratch belongs to the block and no task reads
//! another task's result. The host acquires all results at successful launch completion and then retires the lease
//! on this generation. Producers and consumers inside a launch would require a separate publication protocol.

/// Number of lanes participating in each block's scratch reuse barrier.
const THREADS: usize = 128;

/// State shared by the lanes of one block. No transition waits for a different block.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Worker {
    Ready,
    Computing(usize),
    Exited,
}

/// A failed launch quarantines its storage. A successful one retains it until the host accepts the outputs.
#[derive(Clone, PartialEq, Eq)]
enum Phase {
    Idle,
    Running,
    Completed,
    Failed,
}

/// Separate storage for the global ticket, block-local scratch and the per-task completion records prevents
/// aliasing in the model. A completion record identifies the worker that wrote the task's result.
#[derive(Clone)]
struct Queue {
    /// Number of tasks the input and output buffers can hold.
    capacity: u32,

    /// Monotonic host lease identifier. A stale event cannot complete a subsequent launch.
    generation: u64,

    /// Lifecycle of the current lease.
    phase: Phase,

    /// Next ticket, including one terminal ticket per worker.
    counter: u32,

    /// Counter value expected after every worker has exited.
    limit: u32,

    /// One private scratch slot per block.
    workers: Vec<Worker>,

    /// Page count of every initialized, immutable task descriptor.
    pages: Vec<u32>,

    /// Index of the worker that completed each task, absent until its final store.
    owners: Vec<Option<usize>>,
}

impl Queue {
    /// Creates storage without admitting a launch.
    fn new(capacity: u32) -> Self {
        Self {
            capacity,
            generation: 0,
            phase: Phase::Idle,
            counter: 0,
            limit: 0,
            workers: Vec::new(),
            pages: Vec::new(),
            owners: Vec::new(),
        }
    }

    /// Checks the worst-case ticket value before allocating worker or task storage.
    fn claim_limit(tasks: u32, workers: u32) -> Result<u32, &'static str> {
        if workers == 0 {
            return Err("empty worker grid");
        }
        tasks.checked_add(workers).ok_or("ticket counter would wrap")
    }

    /// Reserves the buffers and models the stream-ordered reset that precedes the first claim.
    /// A zero page count is a valid descriptor. An absent descriptor would let a worker read uninitialized input.
    fn reset(&mut self, descriptors: &[Option<u32>], workers: u32) -> Result<u64, &'static str> {
        if self.phase != Phase::Idle {
            return Err("queue storage is leased");
        }
        let tasks = u32::try_from(descriptors.len()).map_err(|_| "queue capacity exceeded")?;
        if tasks > self.capacity {
            return Err("queue capacity exceeded");
        }
        let limit = Self::claim_limit(tasks, workers)?;
        let generation = self.generation.checked_add(1).ok_or("generation exhausted")?;
        self.pages = descriptors.iter().copied().collect::<Option<Vec<_>>>().ok_or("uninitialized task")?;
        self.generation = generation;
        self.counter = 0;
        self.limit = limit;
        self.workers = vec![Worker::Ready; workers as usize];
        self.owners = vec![None; tasks as usize];
        self.phase = Phase::Running;
        Ok(self.generation)
    }

    /// One transition linearizes the atomic increment and broadcasts its old value to the entire worker.
    fn claim(&mut self, generation: u64, worker: usize, lane: usize) -> Result<Option<usize>, &'static str> {
        self.validate_running(generation)?;
        if lane != 0 {
            return Err("only lane zero can claim");
        }
        let slot = self.workers.get_mut(worker).ok_or("unknown worker")?;
        match slot {
            Worker::Ready => (),
            Worker::Computing(_) => return Err("worker scratch still in use"),
            Worker::Exited => return Err("worker already exited"),
        }
        // Each nonterminal claim consumes a unique task. Each terminal claim removes its worker.
        // The checked limit therefore bounds every prefix of the counter's modification order.
        let ticket = self.counter as usize;
        self.counter += 1;
        if ticket < self.owners.len() {
            *slot = Worker::Computing(ticket);
            Ok(Some(ticket))
        } else {
            *slot = Worker::Exited;
            Ok(None)
        }
    }

    /// Records an output and releases block-local scratch only after every lane has finished using it.
    fn finish(&mut self, generation: u64, worker: usize, participants: usize) -> Result<(), &'static str> {
        self.validate_running(generation)?;
        let slot = self.workers.get_mut(worker).ok_or("unknown worker")?;
        let Worker::Computing(task) = *slot else { return Err("worker has no task") };
        if participants != THREADS {
            return Err("divergent block barrier");
        }
        if self.owners[task].is_some() {
            return Err("duplicate task output");
        }
        self.owners[task] = Some(worker);
        *slot = Worker::Ready;
        Ok(())
    }

    /// Delivers the terminal event independently of the ticket count. Failed work never publishes results.
    fn complete(&mut self, generation: u64, success: bool) -> Result<(), &'static str> {
        self.validate_running(generation)?;
        if !success {
            self.phase = Phase::Failed;
            return Err("execution failed");
        }
        if self.workers.iter().any(|worker| *worker != Worker::Exited) {
            return Err("workers still active");
        }
        if self.counter != self.limit {
            return Err("invalid terminal counter");
        }
        if self.owners.iter().any(Option::is_none) {
            return Err("missing task output");
        }
        self.phase = Phase::Completed;
        Ok(())
    }

    /// Consumes the completed generation's output in task order and releases the storage for another reset.
    fn retire(&mut self, generation: u64) -> Result<Vec<usize>, &'static str> {
        if generation != self.generation {
            return Err("stale generation");
        }
        if self.phase != Phase::Completed {
            return Err("no successful completion");
        }
        self.phase = Phase::Idle;
        Ok(self.owners.drain(..).map(Option::unwrap).collect())
    }

    /// Rejects events outside the current launch, including events before the first reset.
    fn validate_running(&self, generation: u64) -> Result<(), &'static str> {
        if generation != self.generation {
            return Err("stale generation");
        }
        if self.phase != Phase::Running {
            return Err("queue is not running");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::cmp::Reverse;

    use pretty_assertions::assert_eq;

    use super::{Queue, THREADS, Worker};

    #[test]
    fn test_queue_claim_limit() {
        assert_eq!(Queue::claim_limit(0, 3), Ok(3));
        assert_eq!(Queue::claim_limit(1, 0), Err("empty worker grid"));
        assert_eq!(Queue::claim_limit(u32::MAX - 3, 3), Ok(u32::MAX));
        assert_eq!(Queue::claim_limit(u32::MAX - 2, 3), Err("ticket counter would wrap"));
        let mut queue = Queue::new(1);
        assert_eq!(queue.reset(&[Some(1)], u32::MAX), Err("ticket counter would wrap"));
        assert_eq!(queue.generation, 0);
    }

    #[test]
    fn test_queue_reset() {
        let mut queue = Queue::new(2);
        assert_eq!(queue.claim(0, 0, 0), Err("queue is not running"));
        assert_eq!(queue.reset(&[Some(1); 3], 1), Err("queue capacity exceeded"));
        assert_eq!(queue.reset(&[Some(1); 2], 0), Err("empty worker grid"));
        assert_eq!(queue.reset(&[Some(1), None], 1), Err("uninitialized task"));
        assert_eq!(queue.generation, 0);
        assert_eq!(queue.reset(&[Some(1); 2], 1), Ok(1));
        assert_eq!(queue.reset(&[Some(1); 2], 1), Err("queue storage is leased"));
        for task in 0..2 {
            assert_eq!(queue.claim(1, 0, 0), Ok(Some(task)));
            assert_eq!(queue.finish(1, 0, THREADS), Ok(()));
        }
        assert_eq!(queue.claim(1, 0, 0), Ok(None));
        assert_eq!(queue.counter, 3);
        assert_eq!(queue.retire(1), Err("no successful completion"));
        assert_eq!(queue.complete(1, true), Ok(()));
        assert_eq!(queue.reset(&[Some(0)], 2), Err("queue storage is leased"));
        assert_eq!(queue.retire(1), Ok(vec![0, 0]));
        assert_eq!(queue.retire(1), Err("no successful completion"));
        assert_eq!(queue.reset(&[Some(0)], 2), Ok(2));
        assert_eq!(queue.claim(1, 0, 0), Err("stale generation"));
        assert_eq!(queue.complete(1, true), Err("stale generation"));
        assert_eq!(queue.retire(1), Err("stale generation"));
        assert_eq!(queue.counter, 0);
        assert_eq!(queue.owners, vec![None]);
        assert_eq!(queue.claim(2, 1, 0), Ok(Some(0)));
        assert_eq!(queue.finish(1, 1, THREADS), Err("stale generation"));
        assert_eq!(queue.finish(2, 1, THREADS), Ok(()));
        assert_eq!(queue.claim(2, 1, 0), Ok(None));
        assert_eq!(queue.claim(2, 0, 0), Ok(None));
        assert_eq!(queue.complete(2, true), Ok(()));
        assert_eq!(queue.retire(2), Ok(vec![1]));
        queue.generation = u64::MAX;
        assert_eq!(queue.reset(&[], 1), Err("generation exhausted"));
    }

    #[test]
    fn test_queue_claim() {
        let mut queue = Queue::new(3);
        let generation = queue.reset(&[Some(1); 3], 2).unwrap();
        assert_eq!(queue.claim(generation, 2, 0), Err("unknown worker"));
        assert_eq!(queue.claim(generation, 0, 1), Err("only lane zero can claim"));
        assert_eq!(queue.claim(generation, 0, 0), Ok(Some(0)));
        assert_eq!(queue.claim(generation, 0, 0), Err("worker scratch still in use"));

        // Delay the first block. The other block can take all remaining tasks and exit independently.
        for task in 1..3 {
            assert_eq!(queue.claim(generation, 1, 0), Ok(Some(task)));
            assert_eq!(queue.finish(generation, 1, THREADS), Ok(()));
        }
        assert_eq!(queue.claim(generation, 1, 0), Ok(None));
        assert_eq!(queue.claim(generation, 1, 0), Err("worker already exited"));
        assert_eq!(queue.counter, 4);
        assert_eq!(queue.complete(generation, true), Err("workers still active"));
        assert_eq!(queue.finish(generation, 0, THREADS), Ok(()));
        assert_eq!(queue.complete(generation, true), Err("workers still active"));
        assert_eq!(queue.claim(generation, 0, 0), Ok(None));
        assert_eq!(queue.complete(generation, true), Ok(()));
        assert_eq!(queue.retire(generation), Ok(vec![0, 1, 1]));
    }

    #[test]
    fn test_queue_claim_serial_residency() {
        let mut queue = Queue::new(3);
        let generation = queue.reset(&[Some(1); 3], 8).unwrap();
        // Only one block is resident at any instant. The first one may consume the entire queue.
        for worker in (0..8).rev() {
            for _ in 0..=3 {
                if queue.claim(generation, worker, 0).unwrap().is_none() {
                    break;
                }
                queue.finish(generation, worker, THREADS).unwrap();
            }
            assert_eq!(queue.workers[worker], Worker::Exited);
        }
        assert_eq!(queue.counter, 11);
        assert_eq!(queue.complete(generation, true), Ok(()));
        assert_eq!(queue.retire(generation), Ok(vec![7, 7, 7]));
    }

    #[test]
    fn test_queue_finish() {
        let mut queue = Queue::new(1);
        let generation = queue.reset(&[Some(0)], 2).unwrap();
        assert_eq!(queue.finish(generation, 0, THREADS), Err("worker has no task"));
        assert_eq!(queue.claim(generation, 0, 0), Ok(Some(0)));
        assert_eq!(queue.finish(generation, 0, THREADS - 1), Err("divergent block barrier"));
        assert_eq!(queue.owners, vec![None]);
        assert_eq!(queue.claim(generation, 0, 0), Err("worker scratch still in use"));
        queue.finish(generation, 0, THREADS).unwrap();
        // Inject the same task into a second block, as if two workers used independent ticket counters.
        queue.workers[1] = Worker::Computing(0);
        assert_eq!(queue.finish(generation, 1, THREADS), Err("duplicate task output"));
        assert_eq!(queue.owners, vec![Some(0)]);
    }

    #[test]
    fn test_queue_complete() {
        let mut queue = Queue::new(1);
        let generation = queue.reset(&[Some(0)], 1).unwrap();
        queue.claim(generation, 0, 0).unwrap();
        queue.finish(generation, 0, THREADS).unwrap();
        queue.claim(generation, 0, 0).unwrap();

        // A terminal count alone cannot prove that a block completed its store.
        let mut missing = queue.clone();
        missing.owners[0] = None;
        assert_eq!(missing.complete(generation, true), Err("missing task output"));
        assert_eq!(missing.retire(generation), Err("no successful completion"));
        let mut extra = queue.clone();
        extra.counter += 1;
        assert_eq!(extra.complete(generation, true), Err("invalid terminal counter"));

        // An asynchronous error after the final claim still prevents publication and reuse.
        assert_eq!(queue.complete(generation, false), Err("execution failed"));
        assert_eq!(queue.retire(generation), Err("no successful completion"));
        assert_eq!(queue.reset(&[Some(0)], 1), Err("queue storage is leased"));
    }

    #[test]
    fn test_queue_complete_all_interleavings() {
        // Every productive ticket requires exactly two transitions, and every worker exits with one more.
        // Enumerating all choices of a runnable block checks both this bound and progress without a grid barrier.
        fn visit(queue: Queue, remaining: usize) -> usize {
            let mut paths = 0;
            for (worker, state) in queue.workers.iter().enumerate() {
                if *state == Worker::Exited {
                    continue;
                }
                assert!(remaining > 0);
                let mut next = queue.clone();
                if *state == Worker::Ready {
                    next.claim(queue.generation, worker, 0).unwrap();
                } else {
                    next.finish(queue.generation, worker, THREADS).unwrap();
                }
                paths += visit(next, remaining - 1);
            }
            if paths == 0 {
                assert_eq!(remaining, 0);
                let mut completed = queue;
                completed.complete(completed.generation, true).unwrap();
                let tasks = completed.owners.len();
                assert_eq!(completed.retire(completed.generation).unwrap().len(), tasks);
                return 1;
            }
            paths
        }

        for (tasks, workers, paths) in [(0, 3, 6), (2, 3, 288), (3, 2, 96), (4, 3, 22968)] {
            let mut queue = Queue::new(tasks);
            queue.reset(&[Some(1); 4][..tasks as usize], workers).unwrap();
            assert_eq!(visit(queue, (tasks * 2 + workers) as usize), paths);
        }
    }

    #[test]
    fn test_queue_compare_assignments() {
        // Every task reads a fixed number of pages. Count pages as units of useful work. This model omits
        // scheduling time, reset and queue traffic, which the device experiment must include.
        const PAGES: [u32; 9] = [8, 1, 1, 1, 8, 1, 1, 1, 8];
        const WORKERS: usize = 4;
        let loads = |owners: &[usize]| {
            assert_eq!(owners.len(), PAGES.len());
            let mut totals = [0; WORKERS];
            for (&worker, pages) in owners.iter().zip(PAGES) {
                totals[worker] += pages;
            }
            totals
        };

        let ordered: [_; PAGES.len()] = std::array::from_fn(|task| task % WORKERS);
        let chunks: [_; PAGES.len()] = std::array::from_fn(|task| (task / 2) % WORKERS);
        let mut descending: [_; PAGES.len()] = std::array::from_fn(|task| task);
        descending.sort_by_key(|&task| (Reverse(PAGES[task]), task));
        let mut bucketed = [0; PAGES.len()];
        for (position, task) in descending.into_iter().enumerate() {
            bucketed[task] = position % WORKERS;
        }
        assert_eq!(loads(&ordered), [24, 2, 2, 2]);
        assert_eq!(loads(&chunks), [17, 2, 9, 2]);
        assert_eq!(bucketed, [0, 3, 0, 1, 1, 2, 3, 0, 2]);
        assert_eq!(loads(&bucketed), [10, 9, 9, 2]);

        // Give the next claim to the first worker available, breaking simultaneous finishes by worker index.
        let mut queue = Queue::new(PAGES.len() as u32);
        let generation = queue.reset(&PAGES.map(Some), WORKERS as u32).unwrap();
        let mut available = [0; WORKERS];
        for _ in 0..PAGES.len() + WORKERS {
            let worker = (0..WORKERS)
                .filter(|&worker| queue.workers[worker] != Worker::Exited)
                .min_by_key(|&worker| (available[worker], worker))
                .unwrap();
            if let Worker::Computing(_) = queue.workers[worker] {
                queue.finish(generation, worker, THREADS).unwrap();
            }
            if let Some(task) = queue.claim(generation, worker, 0).unwrap() {
                available[worker] += queue.pages[task];
            }
        }
        assert_eq!(queue.counter, 13);
        queue.complete(generation, true).unwrap();
        let owners = queue.retire(generation).unwrap();
        assert_eq!(owners, vec![0, 1, 2, 3, 1, 2, 3, 2, 3]);
        assert_eq!(loads(&owners), [8, 9, 3, 10]);
        assert_eq!(available, loads(&owners));
    }
}
