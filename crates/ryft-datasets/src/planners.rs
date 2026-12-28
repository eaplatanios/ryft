//! Assign the examples of a dataset to the rows of every batch before loading any of them.
//!
//! A batch consists of a fixed number of rows, where a row is one index along its leading dimension. Each training step
//! uses one batch. A [`BatchPlanner`] decides which examples the rows of every step hold and returns the decisions for
//! one epoch as an [`EpochPlan`]. A row can hold one example or several.
//!
//! A plan depends only on the number of examples, their sizes, the settings of the planner and the epoch. All processes
//! of a distributed run therefore compute the same plan without communicating. They take the same number of steps, and
//! each process can load only its own rows while knowing the composition of the whole batch.
//!
//! # Choosing a Planner
//!
//! | Planner             | Contents of a Row                        | Use                                     |
//! | ------------------- | ---------------------------------------- | --------------------------------------- |
//! | [`FixedPlanner`]    | The same number of examples in every row | Examples of the same size               |
//! | [`PackedPlanner`]   | As many examples as fit into the row     | Examples of different sizes             |
//! | [`RecordedPlanner`] | The examples that the caller recorded    | Repeating the batches of an earlier run |
//!
//! Call [`BatchPlanner::bucket`] on any of them to give batches of short rows [a smaller shape](#bucketing). Implement
//! [`BatchPlanner`] and [`EpochPlan`] for another strategy.
//!
//! # Packing
//!
//! Suppose that a row has space for 8 tokens and that six examples have `5`, `4`, `3`, `3`, `2` and `1` tokens. With
//! one example per row, they need six rows, and more than half of the space is padding. [`PackedPlanner`] places the
//! largest examples first and puts each one in the fullest row that still has space for it.
//!
//! ```text
//! Row 0    5 5 5 5 5 3 3 3
//! Row 1    2 2 · · · · · ·
//! Row 2    4 4 4 4 3 3 3 1
//! ```
//!
//! Devices that work on different rows of a step wait for the slowest one. The planner therefore also groups rows of
//! similar cost into the same step.
//!
//! # Bucketing
//!
//! A training step is compiled for one shape, so batches usually have the same shape. If the longest row of one batch
//! has 3 tokens and that of another one has 7, a common length of 8 more than doubles the size of the first batch.
//! [`BatchPlanner::bucket`] selects one of a few shapes for each batch instead. With the lengths 4 and 8, the step is
//! compiled twice and the first batch takes half the space.
//!
//! ```text
//!           Longest Row    Length
//! Step 0    3              4
//! Step 1    7              8
//! Step 2    2              4
//! ```
//!
//! All rows of a batch must have the same shape, but a `collate` function only receives the examples of one row.
//! [`BatchPlan::capacities`] tells it the size that the planner selected for the whole batch.

use std::cmp::Reverse;
use std::collections::BTreeSet;
use std::sync::Arc;
use std::{array, iter, mem};

use serde::{Deserialize, Serialize};

use crate::datasets::validate_index;
use crate::orders::fingerprint;
use crate::{DatasetError, EpochOrder, ExampleStatistics, IndexedDataset, Order};

/// Default number of steps that a [`PackedPlanner`] plans together.
const DEFAULT_WINDOW_STEP_COUNT: usize = 16;

/// Share of a full capacity. Shares are fixed-point numbers, so that all platforms compute the same plan.
const FULL_SHARE: u64 = 1 << 32;

/// Strategy that assigns the examples of a dataset to the rows of every step.
///
/// Refer to the [module documentation](self#choosing-a-planner) for help with choosing an implementation.
pub trait BatchPlanner: Send + Sync {
    /// Type of the plans for one epoch.
    type Plan: EpochPlan;

    /// Returns the number of examples in the dataset that this planner is for.
    fn example_count(&self) -> usize;

    /// Returns the number of rows in every batch. Every batch must have at least one row.
    fn row_count(&self) -> usize;

    /// Returns a number that identifies the settings of this planner, including the sizes of the examples.
    ///
    /// Saved training states use this number to detect a change of planner. It must be the same on every platform and
    /// in every run, which [`Hash`](std::hash::Hash) does not promise.
    fn fingerprint(&self) -> u64;

    /// Returns the plan for `epoch`. Repeated calls with the same epoch must return the same plan on every platform.
    ///
    /// # Errors
    ///
    /// Returns a [`DatasetError`] if there is no plan for `epoch`.
    fn plan(&self, epoch: u64) -> Result<Self::Plan, DatasetError>;

    /// Gives each batch the capacities of one of the `buckets` and keeps its rows. The examples have the given `sizes`,
    /// whose costs do not matter here. Refer to [`BucketedPlanner`] for an example and for help with choosing buckets.
    ///
    /// A batch uses the first bucket that has enough space for every row, so list small buckets before large ones.
    ///
    /// # Errors
    ///
    /// Returns [`DatasetError::InvalidArgument`] if this planner and `sizes` are for different numbers of examples,
    /// if there are no buckets, or if a bucket has no capacities or a capacity of zero. [`BatchPlanner::plan`] returns
    /// this error if the rows of a batch do not fit into any bucket.
    fn bucket<const N: usize, B: Into<Arc<[[u64; N]]>>>(
        self,
        sizes: ExampleStatistics<ExampleSize<N>>,
        buckets: B,
    ) -> Result<BucketedPlanner<Self, N>, DatasetError>
    where
        Self: Sized,
    {
        BucketedPlanner::new(self, sizes, buckets)
    }
}

/// Assignment of examples to the rows of every step in one epoch. Call [`BatchPlanner::plan`] to create it.
pub trait EpochPlan: Send + Sync {
    /// Returns the number of steps in this epoch.
    fn step_count(&self) -> usize;

    /// Returns the plan of the batch at `step`, or [`None`] if `step` is out of bounds. The batch must report the epoch
    /// passed to [`BatchPlanner::plan`] and the requested `step`, both counted from zero.
    fn batch(&self, step: usize) -> Option<BatchPlan>;

    /// Returns an iterator over the plans of all batches in the order of their steps.
    fn batches(&self) -> impl Iterator<Item = BatchPlan>
    where
        Self: Sized,
    {
        (0..self.step_count()).filter_map(|step| self.batch(step))
    }
}

/// Indices of the examples in each row of one batch.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchPlan {
    /// Epoch that this batch belongs to.
    epoch: u64,

    /// Step within the epoch.
    step: usize,

    /// Indices of the examples in each row.
    rows: Vec<Vec<usize>>,

    /// Capacities of every row, or an empty vector if the planner does not know them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    capacities: Vec<u64>,
}

impl BatchPlan {
    /// Creates the plan of the batch at `step` of `epoch`. Each element of `rows` holds the indices of the examples in
    /// one row.
    pub fn new(epoch: u64, step: usize, rows: Vec<Vec<usize>>) -> Self {
        Self { epoch, step, rows, capacities: Vec::new() }
    }

    /// Sets the capacities that every row of this batch has.
    pub fn with_capacities<C: Into<Vec<u64>>>(mut self, capacities: C) -> Self {
        self.capacities = capacities.into();
        self
    }

    /// Returns the epoch that this batch belongs to.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Returns the step of this batch within its epoch.
    pub fn step(&self) -> usize {
        self.step
    }

    /// Returns the indices of the examples in each row. A row can be empty if the planner uses [`Remainder::Pad`].
    pub fn rows(&self) -> &[Vec<usize>] {
        &self.rows
    }

    /// Returns the capacities that every row of this batch has. A `collate` function can pad each row to them,
    /// so that all rows of the batch have the same shape. A [`PackedPlanner`] gives all batches the same capacities.
    /// A [`BucketedPlanner`] selects them for each batch. The result is empty for a [`FixedPlanner`], which does not
    /// know the sizes of the examples.
    pub fn capacities(&self) -> &[u64] {
        &self.capacities
    }

    /// Returns an iterator over the indices of all examples in this batch, one row after the other.
    pub fn indices(&self) -> impl Iterator<Item = usize> {
        self.rows.iter().flatten().copied()
    }
}

/// Treatment of the examples at the end of an epoch that do not fill a whole batch.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Remainder {
    /// Leaves the examples out of the epoch. With a shuffled [`Order`], the examples left out can vary between epochs.
    Drop,

    /// Adds a batch in which some rows have fewer examples than usual or none. Use this to evaluate a model, so that
    /// each example counts exactly once.
    Pad,
}

/// [`BatchPlanner`] that places the same number of examples in every row.
///
/// It computes each batch when it is requested, so only the [`EpochOrder`] needs storage between batches.
///
/// ```rust
/// # use ryft_datasets::{BatchPlanner, DatasetError, EpochPlan, FixedPlanner, Remainder};
/// # fn main() -> Result<(), DatasetError> {
/// let examples = vec!["a", "b", "c", "d", "e"];
///
/// // Place two examples in each of two rows.
/// let planner = FixedPlanner::new(&examples, 2, 2, Remainder::Pad)?;
/// let plan = planner.plan(0)?;
/// assert_eq!(plan.step_count(), 2);
/// assert_eq!(plan.batch(0).unwrap().rows(), [[0, 1], [2, 3]]);
/// assert_eq!(plan.batch(1).unwrap().rows(), [vec![4], vec![]]);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug)]
pub struct FixedPlanner {
    /// Number of examples in the dataset.
    example_count: usize,

    /// Number of examples in each full row.
    examples_per_row: usize,

    /// Number of rows in every batch.
    row_count: usize,

    /// Treatment of the examples that do not fill a whole batch.
    remainder: Remainder,

    /// Order in which the examples fill the rows.
    order: Order,
}

impl FixedPlanner {
    /// Creates a planner for `dataset` that visits its examples by increasing index. Call [`Self::with_order`] to
    /// shuffle them.
    ///
    /// # Errors
    ///
    /// Returns [`DatasetError::InvalidArgument`] if `examples_per_row` or `row_count` is zero.
    pub fn new<D: ?Sized + IndexedDataset>(
        dataset: &D,
        examples_per_row: usize,
        row_count: usize,
        remainder: Remainder,
    ) -> Result<Self, DatasetError> {
        if examples_per_row == 0 {
            return Err(DatasetError::InvalidArgument {
                message: "a row must have space for at least one example".to_string(),
            });
        }

        validate_row_count(row_count)?;
        Ok(Self { example_count: dataset.len(), examples_per_row, row_count, remainder, order: Order::Sequential })
    }

    /// Fills the rows in the given `order`.
    pub fn with_order(mut self, order: Order) -> Self {
        self.order = order;
        self
    }
}

impl BatchPlanner for FixedPlanner {
    type Plan = FixedEpochPlan;

    fn example_count(&self) -> usize {
        self.example_count
    }

    fn row_count(&self) -> usize {
        self.row_count
    }

    fn fingerprint(&self) -> u64 {
        fingerprint([
            0,
            self.example_count as u64,
            self.examples_per_row as u64,
            self.row_count as u64,
            self.remainder as u64,
            self.order.fingerprint(),
        ])
    }

    fn plan(&self, epoch: u64) -> Result<Self::Plan, DatasetError> {
        let order = self.order.epoch(epoch, self.example_count)?;

        // Count rows first because the number of examples in a full batch can overflow a `usize`.
        let step_count = match self.remainder {
            Remainder::Drop => order.len() / self.examples_per_row / self.row_count,
            Remainder::Pad => order.len().div_ceil(self.examples_per_row).div_ceil(self.row_count),
        };

        Ok(FixedEpochPlan {
            epoch,
            step_count,
            examples_per_row: self.examples_per_row,
            row_count: self.row_count,
            order,
        })
    }
}

/// [`EpochPlan`] of a [`FixedPlanner`].
#[derive(Clone, Debug)]
pub struct FixedEpochPlan {
    /// Epoch that this plan is for.
    epoch: u64,

    /// Number of steps in the epoch.
    step_count: usize,

    /// Number of examples in each full row.
    examples_per_row: usize,

    /// Number of rows in every batch.
    row_count: usize,

    /// Order in which the examples fill the rows.
    order: EpochOrder,
}

impl EpochPlan for FixedEpochPlan {
    fn step_count(&self) -> usize {
        self.step_count
    }

    fn batch(&self, step: usize) -> Option<BatchPlan> {
        if step >= self.step_count {
            return None;
        }

        // The rows after the last example start and end at the length of the order.
        let boundary = |row: usize| {
            let row = (step * self.row_count).saturating_add(row);
            row.saturating_mul(self.examples_per_row).min(self.order.len())
        };
        let rows = (0..self.row_count)
            .map(|row| (boundary(row)..boundary(row + 1)).map(|position| self.order.get(position).unwrap()).collect())
            .collect();

        Some(BatchPlan::new(self.epoch, step, rows))
    }
}

/// Size of an example, which consists of the amount that it uses of each capacity of a row and its cost.
///
/// For example, a row of a language model can have one capacity for tokens and another one for the tokens that the loss
/// covers. The cost estimates how long a device works on the example relative to others. Its unit does not matter. Use
/// the number of tokens if no better estimate is available.
///
/// Compute the sizes of a dataset with [`ExampleStatistics::load_or_compute`] and pass them to [`PackedPlanner::new`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(into = "(Vec<u64>, u64)", try_from = "(Vec<u64>, u64)")]
pub struct ExampleSize<const N: usize> {
    /// Amount that the example uses of each capacity.
    usage: [u64; N],

    /// Relative time that a device needs for the example.
    cost: u64,
}

impl<const N: usize> ExampleSize<N> {
    /// Creates the size of an example that uses the amount `usage[i]` of the capacity at index `i`.
    pub fn new(usage: [u64; N], cost: u64) -> Self {
        Self { usage, cost }
    }

    /// Returns the amount that the example uses of each capacity.
    pub fn usage(&self) -> &[u64; N] {
        &self.usage
    }

    /// Returns the relative time that a device needs for the example.
    pub fn cost(&self) -> u64 {
        self.cost
    }
}

impl<const N: usize> From<ExampleSize<N>> for (Vec<u64>, u64) {
    fn from(size: ExampleSize<N>) -> Self {
        (size.usage.to_vec(), size.cost)
    }
}

impl<const N: usize> TryFrom<(Vec<u64>, u64)> for ExampleSize<N> {
    type Error = DatasetError;

    fn try_from((usage, cost): (Vec<u64>, u64)) -> Result<Self, Self::Error> {
        let usage = usage.try_into().map_err(|usage: Vec<u64>| DatasetError::InvalidArgument {
            message: format!("expected the usage of {N} capacities but got {}", usage.len()),
        })?;
        Ok(Self { usage, cost })
    }
}

/// [`BatchPlanner`] that packs examples of different sizes into rows with fixed capacities.
///
/// This shortens an epoch in two ways. Packing the rows tightly reduces padding and with it the number of steps.
/// Grouping rows of similar cost into the same step reduces the time that devices wait for the slowest one.
///
/// ```rust
/// # use ryft_datasets::{BatchPlanner, DatasetError, EpochPlan, ExampleSize, ExampleStatistics};
/// # use ryft_datasets::{PackedPlanner, Remainder};
/// # fn main() -> Result<(), DatasetError> {
/// // Use the number of tokens of each example as its cost.
/// let token_counts = [5, 4, 3, 3, 2, 1];
/// let sizes = ExampleStatistics::new(token_counts.map(|count| ExampleSize::new([count], count)));
///
/// // Pack the examples into batches with three rows of eight tokens.
/// let planner = PackedPlanner::new(sizes, [8], 3, Remainder::Pad)?;
/// let plan = planner.plan(0)?;
/// assert_eq!(plan.step_count(), 1);
/// assert_eq!(plan.batch(0).unwrap().rows(), [vec![0, 2], vec![4], vec![1, 3, 5]]);
/// assert_eq!(plan.padding_fractions(), [0.25]);
/// # Ok(())
/// # }
/// ```
///
/// # Windows
///
/// The planner takes the examples in the given [`Order`] and plans several steps at a time. It packs the examples of
/// such a window, sorts the rows by their cost and cuts them into steps. A larger window leaves less padding and
/// balances the steps better, but it also makes the examples within a step more similar to each other. Compare
/// [`PackedEpochPlan::padding_fractions`] and [`PackedEpochPlan::cost_ratio`] for different windows, which does not
/// require running the model. [`Self::with_window_step_count`] changes the window from its default of 16 steps.
///
/// The steps of a window follow the order of the examples in their most expensive rows, so a shuffled order also
/// shuffles the costs of consecutive steps. Examples in rows that do not fill a step move on to the next window. At the
/// end of the epoch, [`Remainder::Drop`] leaves out the rows that come last in the order and [`Remainder::Pad`] adds
/// empty rows.
#[derive(Clone, Debug)]
pub struct PackedPlanner<const N: usize> {
    /// Size of each example.
    sizes: ExampleStatistics<ExampleSize<N>>,

    /// Capacities of each row.
    capacities: [u64; N],

    /// Number of rows in every batch.
    row_count: usize,

    /// Treatment of the rows that do not fill a whole batch.
    remainder: Remainder,

    /// Order in which the windows take the examples.
    order: Order,

    /// Number of steps that are planned together.
    window_step_count: usize,
}

impl<const N: usize> PackedPlanner<N> {
    /// Creates a planner for a dataset whose examples have the given `sizes`. It visits the examples by increasing
    /// index. Call [`Self::with_order`] to shuffle them.
    ///
    /// The total usage of the examples in a row never exceeds any of the `capacities`. To limit the number of examples
    /// in a row, add a capacity of which every example uses `1`.
    ///
    /// # Errors
    ///
    /// Returns [`DatasetError::InvalidArgument`] if `row_count` is zero, if there are no capacities or if one of them
    /// is zero. Returns [`DatasetError::Example`] for the first example that does not fit into an empty row.
    pub fn new(
        sizes: ExampleStatistics<ExampleSize<N>>,
        capacities: [u64; N],
        row_count: usize,
        remainder: Remainder,
    ) -> Result<Self, DatasetError> {
        validate_row_count(row_count)?;
        validate_capacities(&capacities)?;
        for (index, size) in sizes.iter().enumerate() {
            validate_usage(&size.usage, &capacities)
                .map_err(|error| DatasetError::Example { index, source: Box::new(error) })?;
        }

        Ok(Self {
            sizes,
            capacities,
            row_count,
            remainder,
            order: Order::Sequential,
            window_step_count: DEFAULT_WINDOW_STEP_COUNT,
        })
    }

    /// Takes the examples in the given `order`.
    pub fn with_order(mut self, order: Order) -> Self {
        self.order = order;
        self
    }

    /// Plans about `window_step_count` steps together. The default is 16. The value zero has the same effect as one.
    pub fn with_window_step_count(mut self, window_step_count: usize) -> Self {
        self.window_step_count = window_step_count.max(1);
        self
    }

    /// Packs `examples` using best fit in decreasing order of size. No row exceeds a capacity.
    fn pack(&self, mut examples: Vec<PackedExample>) -> Vec<PackedRow<N>> {
        // Place large examples first, because small ones fit into the remaining space of the rows.
        examples.sort_unstable_by_key(|example| (Reverse(example.share), example.position));

        let mut rows = Vec::<PackedRow<N>>::new();
        let mut rows_by_share = BTreeSet::new();
        for example in examples {
            let size = &self.sizes[example.index];

            // Search for the fullest row with enough space. A row that has used more than `limit` of some capacity
            // cannot have enough space, which skips many of the full rows.
            let limit = FULL_SHARE - self.shares(&size.usage).into_iter().min().unwrap();
            let entry = rows_by_share.range(..=(limit, Reverse(0))).rev().copied().find(|(_, Reverse(row))| {
                let row: &PackedRow<N> = &rows[*row];
                (0..N).all(|index| size.usage[index] <= self.capacities[index] - row.usage[index])
            });
            let row_index = match entry {
                Some(entry) => {
                    rows_by_share.remove(&entry);
                    entry.1.0
                }
                None => {
                    rows.push(PackedRow { usage: [0; N], cost: 0, share: 0, examples: Vec::new() });
                    rows.len() - 1
                }
            };

            let row = &mut rows[row_index];
            row.usage = array::from_fn(|index| row.usage[index] + size.usage[index]);
            row.cost += size.cost as u128;
            row.share = self.shares(&row.usage).into_iter().max().unwrap();
            row.examples.push(example);
            rows_by_share.insert((row.share, Reverse(row_index)));
        }

        rows
    }

    /// Returns the share of each capacity that `usage` amounts to, rounded down. [`FULL_SHARE`] is the whole capacity.
    fn shares(&self, usage: &[u64; N]) -> [u64; N] {
        array::from_fn(|index| (usage[index] as u128 * FULL_SHARE as u128 / self.capacities[index] as u128) as u64)
    }
}

impl<const N: usize> BatchPlanner for PackedPlanner<N> {
    type Plan = PackedEpochPlan<N>;

    fn example_count(&self) -> usize {
        self.sizes.len()
    }

    fn row_count(&self) -> usize {
        self.row_count
    }

    fn fingerprint(&self) -> u64 {
        let settings = [
            1,
            self.sizes.len() as u64,
            N as u64,
            self.row_count as u64,
            self.remainder as u64,
            self.order.fingerprint(),
            self.window_step_count as u64,
        ];
        let sizes = self.sizes.iter().flat_map(|size| size.usage.into_iter().chain([size.cost]));
        fingerprint(settings.into_iter().chain(self.capacities).chain(sizes))
    }

    fn plan(&self, epoch: u64) -> Result<Self::Plan, DatasetError> {
        let order = self.order.epoch(epoch, self.sizes.len())?;
        let mut examples = order.iter().enumerate().peekable();
        let window_row_count = self.row_count.saturating_mul(self.window_step_count) as u128;

        let mut indices = Vec::with_capacity(order.len());
        let mut row_offsets = vec![0];
        let mut usage = [0u128; N];
        let mut cost = 0u128;
        let mut largest_costs = 0u128;

        let mut window = Vec::<PackedExample>::new();
        while !window.is_empty() || examples.peek().is_some() {
            // Fill the window until its examples need at least `window_row_count` rows, even with perfect packing. The
            // examples that the last window left over need fewer than `row_count` rows, so every window adds new ones.
            let mut window_usage = [0u128; N];
            for example in &window {
                let size = &self.sizes[example.index];
                window_usage = array::from_fn(|index| window_usage[index] + size.usage[index] as u128);
            }
            while (0..N).all(|index| window_usage[index] < self.capacities[index] as u128 * window_row_count)
                && let Some((position, index)) = examples.next()
            {
                let size = &self.sizes[index];
                window_usage = array::from_fn(|index| window_usage[index] + size.usage[index] as u128);
                let share = self.shares(&size.usage).into_iter().max().unwrap();
                window.push(PackedExample { position, index, share });
            }

            let mut rows = self.pack(mem::take(&mut window));
            let excess_row_count = rows.len() % self.row_count;
            if excess_row_count > 0 && examples.peek().is_some() {
                // Pack the examples of the emptiest rows again, together with those of the next window.
                rows.sort_unstable_by_key(|row| (row.share, row.position()));
                window.extend(rows.drain(..excess_row_count).flat_map(|row| row.examples));
            } else if excess_row_count > 0 && self.remainder == Remainder::Drop {
                // Choose the rows by their position, because dropping the cheapest ones would favor long examples.
                rows.sort_unstable_by_key(PackedRow::position);
                rows.truncate(rows.len() - excess_row_count);
            }

            // Cut the rows into steps of similar cost. Then sort the steps by the position of a single example, which
            // does not depend on their cost if the order is shuffled.
            rows.sort_unstable_by_key(|row| (Reverse(row.cost), row.position()));
            let mut steps = rows.chunks(self.row_count).collect::<Vec<_>>();
            steps.sort_unstable_by_key(|step| step[0].position());
            for step in steps {
                largest_costs += step[0].cost;

                // Alternate between expensive and cheap rows. Each device holds a contiguous range of rows, so the
                // ranges have similar total costs if they consist of several rows.
                let mut remaining_rows = step.iter();
                for row_index in 0..self.row_count {
                    let row = if row_index % 2 == 0 { remaining_rows.next() } else { remaining_rows.next_back() };
                    if let Some(row) = row {
                        usage = array::from_fn(|index| usage[index] + row.usage[index] as u128);
                        cost += row.cost;
                        indices.extend(row.examples.iter().map(|example| example.index));
                    }

                    row_offsets.push(indices.len());
                }
            }
        }

        let row_count = row_offsets.len() - 1;
        let padding_fractions = array::from_fn(|index| match row_count {
            0 => 0.0,
            _ => 1.0 - usage[index] as f64 / (self.capacities[index] as f64 * row_count as f64),
        });
        let cost_ratio = if cost == 0 { 1.0 } else { largest_costs as f64 * self.row_count as f64 / cost as f64 };

        Ok(PackedEpochPlan {
            epoch,
            capacities: self.capacities,
            row_count: self.row_count,
            indices,
            row_offsets,
            padding_fractions,
            cost_ratio,
        })
    }
}

/// [`EpochPlan`] of a [`PackedPlanner`]. It stores the indices of all examples in the epoch.
#[derive(Clone, Debug)]
pub struct PackedEpochPlan<const N: usize> {
    /// Epoch that this plan is for.
    epoch: u64,

    /// Capacities of each row.
    capacities: [u64; N],

    /// Number of rows in every batch.
    row_count: usize,

    /// Indices of the examples in all rows of the epoch.
    indices: Vec<usize>,

    /// Start of each row in `indices`, followed by the total number of indices.
    row_offsets: Vec<usize>,

    /// Fraction of each capacity that no example uses.
    padding_fractions: [f64; N],

    /// Ratio between the largest and the mean cost of the rows in a step, weighted by the mean cost.
    cost_ratio: f64,
}

impl<const N: usize> PackedEpochPlan<N> {
    /// Returns the fraction of each capacity that the examples leave unused, including rows without examples.
    pub fn padding_fractions(&self) -> [f64; N] {
        self.padding_fractions
    }

    /// Returns the total cost of the most expensive row in each step, divided by the total of the mean row costs.
    ///
    /// If each device holds one row, this is the duration of the epoch relative to a perfect balance. For example, a
    /// result of `1.05` means that the epoch takes 5% longer because devices wait for each other.
    pub fn cost_ratio(&self) -> f64 {
        self.cost_ratio
    }
}

impl<const N: usize> EpochPlan for PackedEpochPlan<N> {
    fn step_count(&self) -> usize {
        (self.row_offsets.len() - 1) / self.row_count
    }

    fn batch(&self, step: usize) -> Option<BatchPlan> {
        if step >= self.step_count() {
            return None;
        }

        let first_row = step * self.row_count;
        let rows = self.row_offsets[first_row..=first_row + self.row_count]
            .windows(2)
            .map(|offsets| self.indices[offsets[0]..offsets[1]].to_vec())
            .collect();
        Some(BatchPlan::new(self.epoch, step, rows).with_capacities(self.capacities))
    }
}

/// [`BatchPlanner`] that selects the capacities of each batch from a few choices, which are called buckets.
///
/// Another planner assigns the examples to rows. This one then gives the batch the first bucket in which each of its
/// rows fits. A `collate` function reads it from [`BatchPlan::capacities`] and pads its row to that size. Batches in
/// the same bucket have the same shape, so a compiled training step needs at most one version for each bucket.
///
/// Call [`BatchPlanner::bucket`] to create this planner.
///
/// ```rust
/// # use ryft_datasets::{BatchPlanner, DataLoader, DatasetError, EpochPlan, ExampleSize, ExampleStatistics};
/// # use ryft_datasets::{FixedPlanner, IndexedDataset, Remainder};
/// # fn main() -> Result<(), DatasetError> {
/// let examples = vec![vec![1, 2, 3], vec![4], vec![5, 6, 7, 8, 9], vec![10, 11]];
/// let sizes = examples.iter().map(|tokens| ExampleSize::new([tokens.len() as u64], tokens.len() as u64));
/// let sizes = ExampleStatistics::new(sizes.collect::<Vec<_>>());
///
/// // Place one example in each of two rows. A batch has space for four or for eight tokens per row.
/// let planner = FixedPlanner::new(&examples, 1, 2, Remainder::Drop)?.bucket(sizes, [[4], [8]])?;
/// assert_eq!(planner.plan(0)?.padding_fractions(), [1.0 - 11.0 / 24.0]);
///
/// let loader = DataLoader::new(examples, planner, |context, examples| {
///     let mut tokens = examples.concat();
///     tokens.resize(context.plan().capacities()[0] as usize, 0);
///     Ok(tokens)
/// })?;
///
/// let batches = loader.map(|batch| Ok(batch?.into_value())).collect::<Result<Vec<_>, DatasetError>>()?;
/// assert_eq!(batches[0], [[1, 2, 3, 0], [4, 0, 0, 0]]);
/// assert_eq!(batches[1], [[5, 6, 7, 8, 9, 0, 0, 0], [10, 11, 0, 0, 0, 0, 0, 0]]);
/// # Ok(())
/// # }
/// ```
///
/// # Choosing Buckets
///
/// More buckets leave less padding, but each of them can require another compilation. Compare
/// [`BucketedEpochPlan::padding_fractions`] for different choices, which does not require running the model. Lengths
/// that grow by a constant factor bound the padding of the longest row in each batch relative to its size. For example,
/// the lengths 512, 724, and 1024 grow by a factor of about 1.41.
///
/// To pack the examples as well, bucket a [`PackedPlanner`] and use its capacities as the last bucket.
#[derive(Clone, Debug)]
pub struct BucketedPlanner<P, const N: usize> {
    /// Planner that assigns the examples to rows.
    planner: P,

    /// Size of each example.
    sizes: ExampleStatistics<ExampleSize<N>>,

    /// Capacities of the rows in each bucket.
    buckets: Arc<[[u64; N]]>,
}

impl<P: BatchPlanner, const N: usize> BucketedPlanner<P, N> {
    /// Creates a planner from the arguments of [`BatchPlanner::bucket`].
    pub(crate) fn new<B: Into<Arc<[[u64; N]]>>>(
        planner: P,
        sizes: ExampleStatistics<ExampleSize<N>>,
        buckets: B,
    ) -> Result<Self, DatasetError> {
        if planner.example_count() != sizes.len() {
            return Err(DatasetError::InvalidArgument {
                message: format!(
                    "the planner is for {} examples but there are {} sizes",
                    planner.example_count(),
                    sizes.len(),
                ),
            });
        }

        let buckets = buckets.into();
        if buckets.is_empty() {
            return Err(DatasetError::InvalidArgument { message: "there must be at least one bucket".to_string() });
        }

        buckets.iter().try_for_each(|capacities| validate_capacities(capacities))?;
        Ok(Self { planner, sizes, buckets })
    }
}

impl<P: BatchPlanner, const N: usize> BatchPlanner for BucketedPlanner<P, N> {
    type Plan = BucketedEpochPlan<P::Plan, N>;

    fn example_count(&self) -> usize {
        self.planner.example_count()
    }

    fn row_count(&self) -> usize {
        self.planner.row_count()
    }

    fn fingerprint(&self) -> u64 {
        let settings = [3, self.planner.fingerprint(), N as u64, self.buckets.len() as u64];
        let sizes = self.sizes.iter().flat_map(|size| size.usage);
        fingerprint(settings.into_iter().chain(self.buckets.iter().flatten().copied()).chain(sizes))
    }

    fn plan(&self, epoch: u64) -> Result<Self::Plan, DatasetError> {
        let plan = self.planner.plan(epoch)?;
        let mut bucket_indices = Vec::with_capacity(plan.step_count());
        let mut total_usage = [0u128; N];
        let mut total_capacities = [0u128; N];
        for batch in plan.batches() {
            // Find the largest usage of each capacity by any row. All rows of the batch must fit into the same bucket.
            let mut largest_usage = [0u128; N];
            for row in batch.rows() {
                let mut usage = [0u128; N];
                for example in row {
                    let size = &self.sizes[*example];
                    usage = array::from_fn(|index| usage[index] + size.usage[index] as u128);
                }

                largest_usage = array::from_fn(|index| largest_usage[index].max(usage[index]));
                total_usage = array::from_fn(|index| total_usage[index] + usage[index]);
            }

            let bucket_index = self
                .buckets
                .iter()
                .position(|capacities| {
                    iter::zip(largest_usage, capacities).all(|(usage, space)| usage <= *space as u128)
                })
                .ok_or_else(|| DatasetError::InvalidArgument {
                    message: format!(
                        "the rows of step {} in epoch {} need the capacities {:?} but no bucket has that much space",
                        batch.step(),
                        epoch,
                        largest_usage,
                    ),
                })?;
            let row_count = batch.rows().len() as u128;
            let capacities = &self.buckets[bucket_index];
            total_capacities = array::from_fn(|index| total_capacities[index] + capacities[index] as u128 * row_count);
            bucket_indices.push(bucket_index);
        }

        let padding_fractions = array::from_fn(|index| match total_capacities[index] {
            0 => 0.0,
            capacity => 1.0 - total_usage[index] as f64 / capacity as f64,
        });

        Ok(BucketedEpochPlan { plan, buckets: Arc::clone(&self.buckets), bucket_indices, padding_fractions })
    }
}

/// [`EpochPlan`] of a [`BucketedPlanner`] that wraps a planner with plans of type `P`.
#[derive(Clone, Debug)]
pub struct BucketedEpochPlan<P, const N: usize> {
    /// Assignment of the examples to rows.
    plan: P,

    /// Capacities of the rows in each bucket.
    buckets: Arc<[[u64; N]]>,

    /// Index of the bucket of each step.
    bucket_indices: Vec<usize>,

    /// Fraction of each capacity that no example uses.
    padding_fractions: [f64; N],
}

impl<P, const N: usize> BucketedEpochPlan<P, N> {
    /// Returns the fraction of each capacity that the examples leave unused in the selected buckets, including rows
    /// without examples.
    pub fn padding_fractions(&self) -> [f64; N] {
        self.padding_fractions
    }
}

impl<P: EpochPlan, const N: usize> EpochPlan for BucketedEpochPlan<P, N> {
    fn step_count(&self) -> usize {
        self.plan.step_count()
    }

    fn batch(&self, step: usize) -> Option<BatchPlan> {
        let capacities = self.buckets[*(*self.bucket_indices).get(step)?];
        Some(self.plan.batch(step)?.with_capacities(capacities))
    }
}

/// [`BatchPlanner`] that repeats recorded batches, for example to compare two trainers on exactly the same data.
///
/// Every plan can be recorded, and a [`BatchPlan`] can be serialized to keep the recording in a file. Planning an epoch
/// that is not part of the recording returns [`DatasetError::InvalidArgument`].
///
/// ```rust
/// # use ryft_datasets::{BatchPlanner, DatasetError, EpochPlan, FixedPlanner, Order, RecordedPlanner, Remainder};
/// # fn main() -> Result<(), DatasetError> {
/// let examples = vec!["a", "b", "c", "d", "e"];
/// let planner = FixedPlanner::new(&examples, 1, 2, Remainder::Drop)?.with_order(Order::Shuffled { seed: 42 });
/// let batches = planner.plan(0)?.batches().collect::<Vec<_>>();
///
/// let recorded = RecordedPlanner::new(&examples, batches.clone())?;
/// assert_eq!(recorded.plan(0)?.batches().collect::<Vec<_>>(), batches);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug)]
pub struct RecordedPlanner {
    /// Number of examples in the dataset.
    example_count: usize,

    /// Number of rows in every batch.
    row_count: usize,

    /// Batches of each epoch.
    epochs: Vec<Arc<[BatchPlan]>>,
}

impl RecordedPlanner {
    /// Creates a planner that returns `batches`, which can span several epochs. The batches must be in the order of
    /// their epochs and steps and start with the first step of epoch `0`.
    ///
    /// # Errors
    ///
    /// Returns [`DatasetError::InvalidArgument`] if there are no batches, if a batch is missing or out of order, if the
    /// batches differ in their number of rows or if an index is out of bounds for `dataset`.
    pub fn new<D: ?Sized + IndexedDataset, B: IntoIterator<Item = BatchPlan>>(
        dataset: &D,
        batches: B,
    ) -> Result<Self, DatasetError> {
        let example_count = dataset.len();
        let mut row_count = None;
        let mut epochs = Vec::<Vec<BatchPlan>>::new();
        for batch in batches {
            let row_count = *row_count.get_or_insert(batch.rows.len());
            if batch.rows.len() != row_count {
                return Err(DatasetError::InvalidArgument {
                    message: format!("expected a row count of {row_count} but got {}", batch.rows.len()),
                });
            }

            for index in batch.indices() {
                validate_index(index, example_count)?;
            }

            if batch.step == 0 && batch.epoch == epochs.len() as u64 {
                epochs.push(Vec::new());
            }

            let epoch_count = epochs.len() as u64;
            match epochs.last_mut() {
                Some(steps) if batch.epoch == epoch_count - 1 && batch.step == steps.len() => steps.push(batch),
                _ => {
                    let BatchPlan { epoch, step, .. } = batch;
                    return Err(DatasetError::InvalidArgument {
                        message: format!("step {step} of epoch {epoch} does not follow the batch before it"),
                    });
                }
            }
        }

        let Some(row_count) = row_count else {
            return Err(DatasetError::InvalidArgument {
                message: "a recording must have at least one batch".to_string(),
            });
        };

        validate_row_count(row_count)?;

        Ok(Self { example_count, row_count, epochs: epochs.into_iter().map(Arc::from).collect() })
    }
}

impl BatchPlanner for RecordedPlanner {
    type Plan = RecordedEpochPlan;

    fn example_count(&self) -> usize {
        self.example_count
    }

    fn row_count(&self) -> usize {
        self.row_count
    }

    fn fingerprint(&self) -> u64 {
        let rows = self.epochs.iter().flat_map(|batches| {
            let rows = batches.iter().flat_map(|batch| &batch.rows);
            let values = rows.flat_map(|row| [row.len()].into_iter().chain(row.iter().copied()));
            [batches.len()].into_iter().chain(values)
        });
        let settings = [2, self.example_count, self.row_count].into_iter().chain(rows).map(|value| value as u64);

        // Leave out missing capacities, because saved states contain the fingerprints of recordings without them.
        let batches = self.epochs.iter().flat_map(|batches| batches.iter());
        let has_capacities = batches.clone().any(|batch| !batch.capacities.is_empty());
        let capacities = batches
            .filter(|_| has_capacities)
            .flat_map(|batch| [batch.capacities.len() as u64].into_iter().chain(batch.capacities.iter().copied()));
        fingerprint(settings.chain(capacities))
    }

    fn plan(&self, epoch: u64) -> Result<Self::Plan, DatasetError> {
        let batches = usize::try_from(epoch).ok().and_then(|epoch| self.epochs.as_slice().get(epoch));
        match batches {
            Some(batches) => Ok(RecordedEpochPlan { batches: batches.clone() }),
            None => Err(DatasetError::InvalidArgument {
                message: format!("epoch {epoch} is not part of the recording, which has {} epochs", self.epochs.len()),
            }),
        }
    }
}

/// [`EpochPlan`] of a [`RecordedPlanner`]. Clones share the same batches.
#[derive(Clone, Debug)]
pub struct RecordedEpochPlan {
    /// Batches in the order of their steps.
    batches: Arc<[BatchPlan]>,
}

impl EpochPlan for RecordedEpochPlan {
    fn step_count(&self) -> usize {
        self.batches.len()
    }

    fn batch(&self, step: usize) -> Option<BatchPlan> {
        (*self.batches).get(step).cloned()
    }
}

/// Example that a [`PackedPlanner`] places in a row.
#[derive(Copy, Clone, Debug)]
struct PackedExample {
    /// Position of the example in the order of the epoch.
    position: usize,

    /// Index of the example in the dataset.
    index: usize,

    /// Largest share of any capacity that the example uses.
    share: u64,
}

/// Row that a [`PackedPlanner`] has placed at least one example in.
#[derive(Clone, Debug)]
struct PackedRow<const N: usize> {
    /// Total amount that the examples use of each capacity.
    usage: [u64; N],

    /// Total cost of the examples. A row can contain several examples with costs near `u64::MAX`.
    cost: u128,

    /// Largest share of any capacity that the examples use.
    share: u64,

    /// Examples in the order in which they were placed.
    examples: Vec<PackedExample>,
}

impl<const N: usize> PackedRow<N> {
    /// Returns the position of the first example that was placed in this row.
    fn position(&self) -> usize {
        self.examples[0].position
    }
}

/// Returns an error if batches with `row_count` rows would be empty.
pub(crate) fn validate_row_count(row_count: usize) -> Result<(), DatasetError> {
    if row_count == 0 {
        return Err(DatasetError::InvalidArgument { message: "a batch must have at least one row".to_string() });
    }

    Ok(())
}

/// Returns an error if rows with the given `capacities` could not hold any example.
pub(crate) fn validate_capacities(capacities: &[u64]) -> Result<(), DatasetError> {
    if capacities.is_empty() || capacities.contains(&0) {
        return Err(DatasetError::InvalidArgument {
            message: "a row must have at least one capacity and none of them can be zero".to_string(),
        });
    }

    Ok(())
}

/// Returns an error if an example with the given `usage` does not fit into an empty row with the given `capacities`.
pub(crate) fn validate_usage(usage: &[u64], capacities: &[u64]) -> Result<(), DatasetError> {
    match usage.iter().zip(capacities).find(|(usage, capacity)| usage > capacity) {
        Some((usage, capacity)) => Err(DatasetError::InvalidArgument {
            message: format!("the example uses {usage} of a capacity of {capacity}"),
        }),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use crate::MixtureComponent;

    use super::*;

    /// Returns sizes with one capacity for tokens and one for targets. Most examples are short and some are long.
    fn sizes(count: u64) -> ExampleStatistics<ExampleSize<2>> {
        let sizes = (0..count).map(|index| {
            let token_count = 8 + ((fingerprint([1, index]) % 1_016) >> (fingerprint([2, index]) % 5));
            let target_count = 1 + fingerprint([3, index]) % token_count;
            ExampleSize::new([token_count, target_count], token_count + token_count * token_count / 1_024)
        });
        ExampleStatistics::new(sizes.collect::<Vec<_>>())
    }

    #[test]
    fn test_batch_plan_new() {
        let batch = BatchPlan::new(3, 7, vec![vec![4, 2], vec![], vec![9]]);
        assert_eq!(batch.epoch(), 3);
        assert_eq!(batch.step(), 7);
        assert_eq!(batch.rows(), [vec![4, 2], vec![], vec![9]]);
        assert_eq!(batch.indices().collect::<Vec<_>>(), [4, 2, 9]);

        let serialized = serde_json::to_string(&batch).unwrap();
        assert_eq!(serialized, r#"{"epoch":3,"step":7,"rows":[[4,2],[],[9]]}"#);
        assert_eq!(serde_json::from_str::<BatchPlan>(&serialized).unwrap(), batch);
    }

    #[test]
    fn test_batch_plan_with_capacities() {
        let batch = BatchPlan::new(0, 1, vec![vec![2]]);
        assert!(batch.capacities().is_empty());

        let batch = batch.with_capacities([8, 3]);
        assert_eq!(batch.capacities(), [8, 3]);

        let serialized = serde_json::to_string(&batch).unwrap();
        assert_eq!(serialized, r#"{"epoch":0,"step":1,"rows":[[2]],"capacities":[8,3]}"#);
        assert_eq!(serde_json::from_str::<BatchPlan>(&serialized).unwrap(), batch);
    }

    #[test]
    fn test_fixed_planner_new() {
        let examples = vec![(); 10];
        assert!(matches!(
            FixedPlanner::new(&examples, 0, 2, Remainder::Pad),
            Err(DatasetError::InvalidArgument { message })
                if message == "a row must have space for at least one example",
        ));
        assert!(matches!(
            FixedPlanner::new(&examples, 2, 0, Remainder::Pad),
            Err(DatasetError::InvalidArgument { message }) if message == "a batch must have at least one row",
        ));
    }

    #[test]
    fn test_fixed_planner_with_order() {
        // A mixture determines the number of steps by the length of its epoch.
        let examples = vec![(); 10];
        let components = Arc::new([
            MixtureComponent::new(&examples[..2], 1, Order::Sequential),
            MixtureComponent::new(&examples[2..], 1, Order::Sequential),
        ]);
        for (epoch_length, step_counts) in [(5, [1, 2]), (23, [5, 6])] {
            let order = Order::Mixed { components: components.clone(), epoch_length };
            let indices = order.epoch(1, 10).unwrap().iter().collect::<Vec<_>>();
            for (remainder, step_count) in [Remainder::Drop, Remainder::Pad].into_iter().zip(step_counts) {
                let planner = FixedPlanner::new(&examples, 2, 2, remainder).unwrap().with_order(order.clone());
                let plan = planner.plan(1).unwrap();
                assert_eq!(plan.step_count(), step_count);
                let planned = plan.batches().flat_map(|batch| batch.rows.concat()).collect::<Vec<_>>();
                assert_eq!(planned, indices[..epoch_length.min(step_count * 4)]);
            }
        }
    }

    #[test]
    fn test_fixed_planner_fingerprint() {
        // Compare the exact result, because a changed fingerprint breaks saved states.
        let examples = vec![(); 10];
        let planner = FixedPlanner::new(&examples, 2, 3, Remainder::Pad).unwrap();
        assert_eq!(planner.fingerprint(), 0xe3db6251785603e8);

        for other in [
            FixedPlanner::new(&examples[1..], 2, 3, Remainder::Pad).unwrap(),
            FixedPlanner::new(&examples, 3, 2, Remainder::Pad).unwrap(),
            FixedPlanner::new(&examples, 2, 3, Remainder::Drop).unwrap(),
            planner.clone().with_order(Order::Shuffled { seed: 0 }),
        ] {
            assert_ne!(other.fingerprint(), planner.fingerprint());
        }
    }

    #[test]
    fn test_fixed_planner_plan() {
        let examples = vec![(); 10];
        let planner = FixedPlanner::new(&examples, 2, 2, Remainder::Pad).unwrap();
        assert_eq!(planner.example_count(), 10);
        assert_eq!(planner.row_count(), 2);

        let plan = planner.plan(5).unwrap();
        assert_eq!(plan.step_count(), 3);
        assert_eq!(
            plan.batches().collect::<Vec<_>>(),
            [
                BatchPlan::new(5, 0, vec![vec![0, 1], vec![2, 3]]),
                BatchPlan::new(5, 1, vec![vec![4, 5], vec![6, 7]]),
                BatchPlan::new(5, 2, vec![vec![8, 9], vec![]]),
            ],
        );
        assert_eq!(plan.batch(3), None);

        // Without padding, the last two examples in the order are left out.
        let order = Order::Shuffled { seed: 42 };
        let indices = order.epoch(1, 10).unwrap().iter().collect::<Vec<_>>();
        let planner = FixedPlanner::new(&examples, 2, 2, Remainder::Drop).unwrap().with_order(order);
        let plan = planner.plan(1).unwrap();
        assert_eq!(plan.step_count(), 2);
        assert_eq!(plan.batches().flat_map(|batch| batch.rows.concat()).collect::<Vec<_>>(), indices[..8]);

        // Both policies return the same batches if the examples fill them.
        for remainder in [Remainder::Drop, Remainder::Pad] {
            let plan = FixedPlanner::new(&examples, 5, 2, remainder).unwrap().plan(0).unwrap();
            assert_eq!(
                plan.batches().map(|batch| batch.rows).collect::<Vec<_>>(),
                [[[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]],
            );
            assert_eq!(FixedPlanner::new(&examples[..0], 5, 2, remainder).unwrap().plan(0).unwrap().step_count(), 0);
        }

        // A step can have space for more examples than a `usize` can count, so even the largest dataset falls short.
        let plan = FixedPlanner::new(&examples, usize::MAX, 3, Remainder::Pad).unwrap().plan(0).unwrap();
        assert_eq!(plan.batches().map(|batch| batch.rows).collect::<Vec<_>>(), [[(0..10).collect(), vec![], vec![]]]);

        let examples = vec![(); usize::MAX];
        let plan = FixedPlanner::new(&examples, usize::MAX, 3, Remainder::Drop).unwrap().plan(0).unwrap();
        assert_eq!(plan.step_count(), 0);
    }

    #[test]
    fn test_example_size_new() {
        let size = ExampleSize::new([5, 2], 7);
        assert_eq!(size.usage(), &[5, 2]);
        assert_eq!(size.cost(), 7);

        let serialized = serde_json::to_string(&size).unwrap();
        assert_eq!(serialized, "[[5,2],7]");
        assert_eq!(serde_json::from_str::<ExampleSize<2>>(&serialized).unwrap(), size);
        assert!(matches!(
            ExampleSize::<3>::try_from((vec![5, 2], 7)),
            Err(DatasetError::InvalidArgument { message }) if message == "expected the usage of 3 capacities but got 2",
        ));
    }

    #[test]
    fn test_packed_planner_new() {
        assert!(matches!(
            PackedPlanner::new(sizes(10), [1_024, 1_024], 0, Remainder::Pad),
            Err(DatasetError::InvalidArgument { message }) if message == "a batch must have at least one row",
        ));
        assert!(matches!(
            PackedPlanner::new(sizes(10), [1_024, 0], 4, Remainder::Pad),
            Err(DatasetError::InvalidArgument { message })
                if message == "a row must have at least one capacity and none of them can be zero",
        ));
        assert!(matches!(
            PackedPlanner::new(ExampleStatistics::new([ExampleSize::new([], 1)]), [], 4, Remainder::Pad),
            Err(DatasetError::InvalidArgument { message })
                if message == "a row must have at least one capacity and none of them can be zero",
        ));

        let sizes = ExampleStatistics::new([[4, 4], [4, 5], [6, 1]].map(|usage| ExampleSize::new(usage, 1)));
        assert_eq!(
            PackedPlanner::new(sizes, [5, 4], 4, Remainder::Pad).unwrap_err(),
            DatasetError::Example {
                index: 1,
                source: Box::new(DatasetError::InvalidArgument {
                    message: "the example uses 5 of a capacity of 4".to_string(),
                }),
            },
        );
    }

    #[test]
    fn test_packed_planner_with_order() {
        // Compare a digest of the whole plan, because all platforms must agree and a changed plan breaks saved states.
        let planner = PackedPlanner::new(sizes(5_000), [2_048, 1_100], 8, Remainder::Pad)
            .unwrap()
            .with_order(Order::Shuffled { seed: 42 })
            .with_window_step_count(4);
        let plan = planner.plan(0).unwrap();
        let values = plan.indices.iter().chain(&plan.row_offsets).map(|value| *value as u64);
        assert_eq!(fingerprint(values), 0xa84332a4e3e44c17);
    }

    #[test]
    fn test_packed_planner_with_window_step_count() {
        let planner = PackedPlanner::new(sizes(5_000), [2_048, 2_048], 8, Remainder::Pad).unwrap();
        assert_eq!(
            planner.clone().with_window_step_count(0).fingerprint(),
            planner.clone().with_window_step_count(1).fingerprint(),
        );

        // A larger window balances the steps better.
        let cost_ratios = [1, 4, 16].map(|window_step_count| {
            let plan = planner.clone().with_window_step_count(window_step_count).plan(0).unwrap();
            assert!(plan.padding_fractions()[0] < 0.03);
            plan.cost_ratio()
        });
        assert!(cost_ratios.is_sorted_by(|left, right| left > right));
        assert!(cost_ratios[2] < 1.05);
    }

    #[test]
    fn test_packed_planner_fingerprint() {
        // Compare the exact result, because a changed fingerprint breaks saved states.
        let planner = PackedPlanner::new(sizes(10), [1_024, 1_024], 4, Remainder::Pad).unwrap();
        assert_eq!(planner.fingerprint(), 0x5cfe8f2122eb0ca0);

        for other in [
            PackedPlanner::new(sizes(9), [1_024, 1_024], 4, Remainder::Pad).unwrap(),
            PackedPlanner::new(sizes(10), [1_024, 1_025], 4, Remainder::Pad).unwrap(),
            PackedPlanner::new(sizes(10), [1_024, 1_024], 5, Remainder::Pad).unwrap(),
            PackedPlanner::new(sizes(10), [1_024, 1_024], 4, Remainder::Drop).unwrap(),
            planner.clone().with_order(Order::Shuffled { seed: 0 }),
            planner.clone().with_window_step_count(1),
        ] {
            assert_ne!(other.fingerprint(), planner.fingerprint());
        }
    }

    #[test]
    fn test_packed_planner_plan() {
        let sizes = sizes(5_000);
        let capacities = [2_048, 1_100];
        for (remainder, window_step_count) in
            [(Remainder::Pad, 1), (Remainder::Pad, 4), (Remainder::Drop, 4), (Remainder::Pad, usize::MAX)]
        {
            let planner = PackedPlanner::new(sizes.clone(), capacities, 8, remainder)
                .unwrap()
                .with_order(Order::Shuffled { seed: 42 })
                .with_window_step_count(window_step_count);
            assert_eq!(planner.example_count(), 5_000);
            assert_eq!(planner.row_count(), 8);

            let plan = planner.plan(0).unwrap();
            let batches = plan.batches().collect::<Vec<_>>();
            assert_eq!(batches.len(), plan.step_count());
            assert_eq!(plan.batch(batches.len()), None);
            for (step, batch) in batches.iter().enumerate() {
                assert_eq!((batch.epoch(), batch.step(), batch.rows().len()), (0, step, 8));
                assert_eq!(batch.capacities(), capacities);
                for row in batch.rows() {
                    for (capacity_index, capacity) in capacities.iter().enumerate() {
                        let usage = row.iter().map(|index| sizes[*index].usage()[capacity_index]).sum::<u64>();
                        assert!(usage <= *capacity);
                    }
                }
            }

            // Each example appears at most once. Only `Remainder::Drop` leaves out some of them.
            let mut indices = batches.iter().flat_map(BatchPlan::indices).collect::<Vec<_>>();
            indices.sort_unstable();
            match remainder {
                Remainder::Drop => {
                    assert!((4_900..5_000).contains(&indices.len()));
                    let count = indices.len();
                    indices.dedup();
                    assert_eq!(indices.len(), count);
                    assert!(batches.iter().flat_map(BatchPlan::rows).all(|row| !row.is_empty()));
                }
                Remainder::Pad => assert_eq!(indices, (0..5_000).collect::<Vec<_>>()),
            }

            // Another epoch has other batches.
            assert_ne!(planner.plan(1).unwrap().batch(0).unwrap().rows(), batches[0].rows());
        }
    }

    #[test]
    fn test_packed_planner_plan_remainder() {
        // Ten rows with one example each fill two batches of four rows. The two rows that come last in the order do not
        // fit, even though other rows are cheaper.
        let sizes = ExampleStatistics::new([1, 2, 3, 4, 5, 6, 7, 8, 9, 10].map(|cost| ExampleSize::new([1], cost)));
        let planner = PackedPlanner::new(sizes.clone(), [1], 4, Remainder::Drop).unwrap();
        let rows = planner.plan(0).unwrap().batches().map(|batch| batch.rows).collect::<Vec<_>>();
        assert_eq!(rows, [[[3], [0], [2], [1]], [[7], [4], [6], [5]]]);

        // With padding, the cheapest rows share a batch with the rows that have no examples.
        let planner = PackedPlanner::new(sizes, [1], 4, Remainder::Pad).unwrap();
        let rows = planner.plan(0).unwrap().batches().map(|batch| batch.rows).collect::<Vec<_>>();
        assert_eq!(
            rows,
            [
                [vec![1], vec![0], vec![], vec![]],
                [vec![5], vec![2], vec![4], vec![3]],
                [vec![9], vec![6], vec![8], vec![7]],
            ],
        );

        let planner = PackedPlanner::new(ExampleStatistics::new([]), [1], 4, Remainder::Pad).unwrap();
        let plan = planner.plan(0).unwrap();
        assert_eq!(plan.step_count(), 0);
        assert_eq!(plan.padding_fractions(), [0.0]);
        assert_eq!(plan.cost_ratio(), 1.0);
    }

    #[test]
    fn test_packed_epoch_plan_padding_fractions() {
        // Three rows fill the first capacity. Two use half of the second capacity each. The fourth row is empty.
        let sizes = [([8, 0], 6), ([4, 2], 2), ([4, 2], 2), ([4, 2], 2), ([4, 2], 2)];
        let sizes = ExampleStatistics::new(sizes.map(|(usage, cost)| ExampleSize::new(usage, cost)));
        let planner = PackedPlanner::new(sizes, [8, 8], 2, Remainder::Pad).unwrap();
        let plan = planner.plan(0).unwrap();
        assert_eq!(plan.step_count(), 2);
        assert_eq!(plan.padding_fractions(), [0.25, 0.75]);
        assert_eq!(plan.cost_ratio(), (6.0 + 4.0) * 2.0 / 14.0);
    }

    #[test]
    fn test_packed_epoch_plan_cost_ratio() {
        // The row with two examples costs twice as much even at the largest possible cost per example.
        let examples = ExampleStatistics::new([2, 1, 1].map(|usage| ExampleSize::new([usage], u64::MAX)));
        let planner = PackedPlanner::new(examples, [2], 2, Remainder::Pad).unwrap();
        let plan = planner.plan(0).unwrap();
        assert_eq!(plan.batch(0).unwrap().rows(), [vec![1, 2], vec![0]]);
        assert_eq!(plan.cost_ratio(), 4.0 / 3.0);
    }

    #[test]
    fn test_batch_planner_bucket() {
        let sizes = sizes(10);
        let planner = FixedPlanner::new(&[(); 10][..], 1, 2, Remainder::Pad).unwrap();
        assert!(matches!(
            planner.clone().bucket(self::sizes(9), [[1_024, 1_024]]),
            Err(DatasetError::InvalidArgument { message })
                if message == "the planner is for 10 examples but there are 9 sizes",
        ));
        assert!(matches!(
            planner.clone().bucket(sizes.clone(), []),
            Err(DatasetError::InvalidArgument { message }) if message == "there must be at least one bucket",
        ));
        assert!(matches!(
            planner.bucket(sizes, [[1_024, 1_024], [2_048, 0]]),
            Err(DatasetError::InvalidArgument { message })
                if message == "a row must have at least one capacity and none of them can be zero",
        ));
    }

    #[test]
    fn test_bucketed_planner_fingerprint() {
        // Compare the exact result, because a changed fingerprint breaks saved states.
        let examples = vec![(); 10];
        let inner = FixedPlanner::new(&examples, 1, 2, Remainder::Pad).unwrap();
        let planner = inner.clone().bucket(sizes(10), [[512, 512], [1_024, 1_024]]).unwrap();
        assert_eq!(planner.fingerprint(), 0x9da261ac82f795cc);

        let other_inner = inner.clone().with_order(Order::Shuffled { seed: 0 });
        let mut other_sizes = sizes(10).to_vec();
        other_sizes[9] = ExampleSize::new([1, 1], 1);
        for other in [
            other_inner.bucket(sizes(10), [[512, 512], [1_024, 1_024]]).unwrap(),
            inner.clone().bucket(ExampleStatistics::new(other_sizes), [[512, 512], [1_024, 1_024]]).unwrap(),
            inner.clone().bucket(sizes(10), [[512, 512], [1_024, 1_025]]).unwrap(),
            inner.bucket(sizes(10), [[1_024, 1_024]]).unwrap(),
        ] {
            assert_ne!(other.fingerprint(), planner.fingerprint());
        }
    }

    #[test]
    fn test_bucketed_planner_plan() {
        let sizes = sizes(5_000);
        let inner = PackedPlanner::new(sizes.clone(), [2_048, 1_100], 8, Remainder::Pad)
            .unwrap()
            .with_order(Order::Shuffled { seed: 42 });
        let buckets = [[1_536, 1_100], [2_048, 800], [2_048, 1_100]];
        let planner = inner.clone().bucket(sizes.clone(), buckets).unwrap();
        assert_eq!(planner.example_count(), 5_000);
        assert_eq!(planner.row_count(), 8);

        // The rows stay the same, and each batch has the first bucket with enough space for its largest rows.
        let inner = inner.plan(1).unwrap();
        let plan = planner.plan(1).unwrap();
        assert_eq!(plan.step_count(), inner.step_count());
        assert_eq!(plan.batch(plan.step_count()), None);
        for (batch, inner) in plan.batches().zip(inner.batches()) {
            assert_eq!((batch.epoch(), batch.step(), batch.rows()), (1, inner.step(), inner.rows()));
            let usage = [0, 1].map(|capacity_index| {
                let rows = batch.rows().iter();
                rows.map(|row| row.iter().map(|index| sizes[*index].usage()[capacity_index]).sum::<u64>())
                    .max()
                    .unwrap()
            });
            let bucket = buckets.iter().find(|bucket| usage[0] <= bucket[0] && usage[1] <= bucket[1]).unwrap();
            assert_eq!(batch.capacities(), bucket);
        }
    }

    #[test]
    fn test_bucketed_planner_plan_with_large_rows() {
        let examples = vec![(); 4];
        let sizes = ExampleStatistics::new([4, 1, 8, 2].map(|usage| ExampleSize::new([usage], 1)));
        let planner = FixedPlanner::new(&examples, 2, 1, Remainder::Drop).unwrap();
        assert_eq!(
            planner.bucket(sizes, [[4], [8]]).unwrap().plan(0).unwrap_err(),
            DatasetError::InvalidArgument {
                message: "the rows of step 1 in epoch 0 need the capacities [10] but no bucket has that much space"
                    .to_string(),
            },
        );

        // The usage of a row can exceed the range of a `u64`.
        let sizes = ExampleStatistics::new([ExampleSize::new([u64::MAX], 1); 2]);
        let planner = FixedPlanner::new(&examples[..2], 2, 1, Remainder::Drop).unwrap();
        assert!(planner.bucket(sizes, [[u64::MAX]]).unwrap().plan(0).is_err());
    }

    #[test]
    fn test_bucketed_epoch_plan_padding_fractions() {
        // The first batch has two rows with space for 4 each. The second one has an empty row and space for 8 per row.
        let examples = vec![(); 3];
        let sizes = ExampleStatistics::new([4, 1, 7].map(|usage| ExampleSize::new([usage], 1)));
        let planner = FixedPlanner::new(&examples, 1, 2, Remainder::Pad).unwrap();
        let planner = planner.bucket(sizes, [[4], [8]]).unwrap();
        assert_eq!(planner.plan(0).unwrap().padding_fractions(), [0.5]);

        let planner = FixedPlanner::new(&examples[..0], 1, 2, Remainder::Pad).unwrap();
        let planner = planner.bucket(ExampleStatistics::new([]), [[4], [8]]).unwrap();
        assert_eq!(planner.plan(0).unwrap().padding_fractions(), [0.0]);
    }

    #[test]
    fn test_recorded_planner_new() {
        let examples = vec![(); 5];
        for (batches, expected_message) in [
            (vec![], "a recording must have at least one batch"),
            (vec![BatchPlan::new(0, 0, vec![])], "a batch must have at least one row"),
            (
                vec![BatchPlan::new(0, 0, vec![vec![0]]), BatchPlan::new(0, 1, vec![vec![1], vec![2]])],
                "expected a row count of 1 but got 2",
            ),
            (
                vec![BatchPlan::new(0, 0, vec![vec![0, 5]])],
                "example index 5 is out of bounds for a dataset of length 5",
            ),
            (vec![BatchPlan::new(1, 0, vec![vec![0]])], "step 0 of epoch 1 does not follow the batch before it"),
            (
                vec![BatchPlan::new(0, 0, vec![vec![0]]), BatchPlan::new(0, 2, vec![vec![1]])],
                "step 2 of epoch 0 does not follow the batch before it",
            ),
            (
                vec![BatchPlan::new(0, 0, vec![vec![0]]), BatchPlan::new(1, 1, vec![vec![1]])],
                "step 1 of epoch 1 does not follow the batch before it",
            ),
        ] {
            assert!(matches!(
                RecordedPlanner::new(&examples, batches),
                Err(DatasetError::InvalidArgument { message }) if message == expected_message,
            ));
        }
    }

    #[test]
    fn test_recorded_planner_fingerprint() {
        // Compare the exact result, because a changed fingerprint breaks saved states.
        let examples = vec![(); 5];
        let planner = RecordedPlanner::new(&examples, [BatchPlan::new(0, 0, vec![vec![0, 1], vec![2]])]).unwrap();
        assert_eq!(planner.fingerprint(), 0x6cf16239483f5f1c);

        // Moving an example to another row changes the fingerprint as well.
        let other = RecordedPlanner::new(&examples, [BatchPlan::new(0, 0, vec![vec![0], vec![1, 2]])]).unwrap();
        assert_ne!(other.fingerprint(), planner.fingerprint());

        // Other capacities change the shapes of the batches.
        let batch = BatchPlan::new(0, 0, vec![vec![0, 1], vec![2]]);
        let recordings = [[4], [8]].map(|capacities| {
            RecordedPlanner::new(&examples, [batch.clone().with_capacities(capacities)]).unwrap().fingerprint()
        });
        assert_ne!(recordings[0], recordings[1]);
        assert_ne!(recordings[0], planner.fingerprint());
    }

    #[test]
    fn test_recorded_planner_plan() {
        let planner = PackedPlanner::new(sizes(200), [1_024, 1_024], 4, Remainder::Pad)
            .unwrap()
            .with_order(Order::Shuffled { seed: 42 });
        let epochs = [0, 1].map(|epoch| planner.plan(epoch).unwrap().batches().collect::<Vec<_>>());

        let recorded = RecordedPlanner::new(&vec![(); 200], epochs.concat()).unwrap();
        assert_eq!(recorded.example_count(), 200);
        assert_eq!(recorded.row_count(), 4);
        for (epoch, batches) in epochs.iter().enumerate() {
            let plan = recorded.plan(epoch as u64).unwrap();
            assert_eq!(plan.step_count(), batches.len());
            assert_eq!(&plan.batches().collect::<Vec<_>>(), batches);
            assert_eq!(plan.batch(batches.len()), None);
        }

        assert!(matches!(
            recorded.plan(2),
            Err(DatasetError::InvalidArgument { message })
                if message == "epoch 2 is not part of the recording, which has 2 epochs",
        ));
    }
}
