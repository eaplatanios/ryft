//! Give different parts of a model different update rules. For example, [`Partition`] can apply momentum to weights and
//! use plain gradient descent for biases. A function of each parameter path assigns the leaf to a group. Each group has
//! its own optimizer and state.
//!
//! If the only two groups are trainable and frozen parameters, use [`Partition::selective`] to create a
//! [`SelectiveTransform`]. Its predicate selects the leaves to freeze.

use std::fmt::Debug;
use std::marker::PhantomData;
use std::sync::Arc;

use ryft_core::{Parameter, ParameterPath, Parameterized};

use crate::combinators::masking::SelectedLeaves;
use crate::combinators::masking::routing::Selection;
use crate::macros::parameterized_state;
use crate::{Optimizer, OptimizerError, SetToZero, UpdateArguments};

// TODO(eaplatanios): Review this module.

parameterized_state! {
    /// State for each optimizer in a [`Partition`], in registration order. With one label, paths begin with
    /// `$.inner_states`. With two labels, they begin with `$.inner_states.0` and `$.inner_states.1`. Adding a third
    /// label nests the previous pair under `$.inner_states.0`, so the first prefix becomes `$.inner_states.0.0`.
    /// The paths omit the labels. Keep the group order and labeling function fixed when restoring a checkpoint.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct PartitionState<P, S> with family PartitionStateFamily and marker leaf {
        /// Group states in registration order.
        inner_states: S,
    }
}

impl<P: Parameter, S> PartitionState<P, S> {
    /// Returns the group states in the nested pairs described by [`PartitionState`].
    #[inline]
    pub fn inner_states(&self) -> &S {
        &self.inner_states
    }
}

/// Routes each leaf to the optimizer for its label. [`Self::new`] takes a labeling function and the first group. Add
/// the remaining groups with [`Self::with_group`]. The function runs once per leaf during initialization and once
/// per leaf on each update. It must return the same label for a given [`ParameterPath`] throughout the run.
///
/// [`Optimizer::initialize`] and [`Optimizer::update`] return [`OptimizerError::InvalidConfiguration`] if a leaf has no
/// registered group. Each optimizer sees only its [`SelectedLeaves`] and keeps statistics under their original paths.
/// A group whose optimizer needs a step count must contain at least one leaf.
///
/// Groups form nested tuples in registration order. For example, optimizers of types `A`, `B` and `C` form
/// `(((A,), B), C)`. Each leaf goes to exactly one optimizer.
#[derive(Clone)]
pub struct Partition<G> {
    /// Function that labels every leaf by its path.
    labels: Labels,

    /// Labels that have an optimizer, in the order in which their optimizers are applied.
    group_labels: Vec<String>,

    /// One optimizer per label, in the order of [`Self::group_labels`].
    groups: G,
}

impl<O> Partition<(O,)> {
    /// Uses `labels` to assign each parameter path to a group and registers `optimizer` for `label`. Call
    /// [`Self::with_group`] for every other label before initializing the state.
    pub fn new<Labeling: 'static + Fn(&ParameterPath) -> String + Send + Sync>(
        labels: Labeling,
        label: impl Into<String>,
        optimizer: O,
    ) -> Self {
        let labels: Labels = Arc::new(labels);
        Self { labels, group_labels: vec![label.into()], groups: (optimizer,) }
    }
}

impl<O> Partition<((O,), SetToZero)> {
    /// Creates a [`SelectiveTransform`] that freezes paths where `freeze_mask` returns `true`. The first group,
    /// `train`, runs `optimizer` on the other leaves. The second group, `freeze`, replaces the selected updates with
    /// zeros.
    pub fn selective<Mask: 'static + Fn(&ParameterPath) -> bool + Send + Sync>(
        optimizer: O,
        freeze_mask: Mask,
    ) -> Self {
        Partition::new(move |path| if freeze_mask(path) { "freeze" } else { "train" }.to_string(), "train", optimizer)
            .with_group("freeze", SetToZero)
            .unwrap()
    }
}

impl<G> Partition<G> {
    /// Appends a group that runs `optimizer` on leaves labeled `label`. The existing groups run first.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `label` already has an optimizer.
    pub fn with_group<O>(self, label: impl Into<String>, optimizer: O) -> Result<Partition<(G, O)>, OptimizerError> {
        let label = label.into();
        if self.group_labels.contains(&label) {
            return Err(OptimizerError::InvalidConfiguration {
                message: format!("the label `{label}` already has an optimizer"),
            });
        }

        let mut group_labels = self.group_labels;
        group_labels.push(label);
        Ok(Partition { labels: self.labels, group_labels, groups: (self.groups, optimizer) })
    }

    /// Returns the labels that have an optimizer, in the order in which their optimizers are applied.
    #[inline]
    pub fn group_labels(&self) -> &[String] {
        &self.group_labels
    }

    /// Returns the optimizers in the nested tuples described by [`Partition`].
    #[inline]
    pub fn groups(&self) -> &G {
        &self.groups
    }

    /// Evaluates the labeling function at `path`, even if the result has no registered optimizer.
    #[inline]
    pub fn label(&self, path: &ParameterPath) -> String {
        (self.labels)(path)
    }

    /// Resolves one path to its group position before running any of the optimizers.
    fn group_index(&self, path: &ParameterPath) -> Result<usize, OptimizerError> {
        let label = self.label(path);
        self.group_labels
            .iter()
            .position(|group| group == &label)
            .ok_or_else(|| {
                let labels = self.group_labels.iter().map(|label| format!("`{label}`")).collect::<Vec<_>>().join(", ");
                OptimizerError::InvalidConfiguration {
                    message: format!(
                        "the leaf at `{path}` has the label `{label}`, which has no optimizer. \
                         Registered labels are {labels}",
                    ),
                }
            })
    }
}

impl<G: Debug> Debug for Partition<G> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // The labeling function is opaque, so it is not rendered.
        formatter
            .debug_struct("Partition")
            .field("group_labels", &self.group_labels)
            .field("groups", &self.groups)
            .finish_non_exhaustive()
    }
}

impl<P: Clone + Parameter, G: groups::Groups<P>> Optimizer<P> for Partition<G> {
    type State<S: Parameterized<P>> = PartitionState<P, G::State>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let mut groups = vec![SelectedLeaves::new(); self.group_labels.len()];
        for (path, parameter) in parameters.named_parameters() {
            let group = self.group_index(&path)?;
            groups[group].insert_parameter(path, parameter)?;
        }

        let inner_states = self.groups.initialize_groups(&groups)?;
        Ok(PartitionState { inner_states, leaf: PhantomData })
    }

    fn update<S: Parameterized<P>>(
        &self,
        mut gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let mut groups = self.group_labels.iter().map(|_| Selection::new()).collect::<Vec<_>>();
        Selection::route(&mut groups, &mut gradients, parameters, |path| self.group_index(path).map(Some))?;

        let inner_states =
            self.groups.update_groups(&mut groups.into_iter(), state.inner_states, parameters, arguments)?;
        Ok((gradients, PartitionState { inner_states, leaf: PhantomData }))
    }
}

/// A [`Partition`] that freezes selected leaves and applies an optimizer to all others. Use [`Partition::selective`] to
/// supply the optimizer and the predicate that selects the leaves to freeze.
pub type SelectiveTransform<O> = Partition<((O,), SetToZero)>;

/// Shared labeling function for the partition.
type Labels = Arc<dyn Fn(&ParameterPath) -> String + Send + Sync>;

/// Visits the optimizers in registration order. Each optimizer receives a selection, even for an empty group.
mod groups {
    use std::vec::IntoIter;

    use ryft_core::{Parameter, Parameterized};

    use crate::combinators::masking::SelectedLeaves;
    use crate::combinators::masking::routing::Selection;
    use crate::{Optimizer, OptimizerError, UpdateArguments};

    /// Dispatches each selection to its optimizer in the nested tuple.
    pub trait Groups<P: Clone + Parameter> {
        /// States in the same order as the groups.
        type State: Parameterized<P>;

        /// Creates every group's state from its selected parameters.
        fn initialize_groups(&self, groups: &[SelectedLeaves<P>]) -> Result<Self::State, OptimizerError>;

        /// Consumes one selection per group and writes the updates to disjoint slots in the caller's gradients.
        fn update_groups<S: Parameterized<P>>(
            &self,
            groups: &mut IntoIter<Selection<'_, P>>,
            state: Self::State,
            parameters: &S,
            arguments: &UpdateArguments<'_, P, S>,
        ) -> Result<Self::State, OptimizerError>;
    }

    impl<P: Clone + Parameter, O: Optimizer<P>> Groups<P> for (O,) {
        type State = O::State<SelectedLeaves<P>>;

        fn initialize_groups(&self, groups: &[SelectedLeaves<P>]) -> Result<Self::State, OptimizerError> {
            self.0.initialize(&groups[0])
        }

        fn update_groups<S: Parameterized<P>>(
            &self,
            groups: &mut IntoIter<Selection<'_, P>>,
            state: Self::State,
            parameters: &S,
            arguments: &UpdateArguments<'_, P, S>,
        ) -> Result<Self::State, OptimizerError> {
            groups.next().unwrap().update(&self.0, state, parameters, arguments)
        }
    }

    impl<P: Clone + Parameter, G: Groups<P>, O: Optimizer<P>> Groups<P> for (G, O) {
        type State = (G::State, O::State<SelectedLeaves<P>>);

        fn initialize_groups(&self, groups: &[SelectedLeaves<P>]) -> Result<Self::State, OptimizerError> {
            let (last, previous) = groups.split_last().unwrap();
            Ok((self.0.initialize_groups(previous)?, self.1.initialize(last)?))
        }

        fn update_groups<S: Parameterized<P>>(
            &self,
            groups: &mut IntoIter<Selection<'_, P>>,
            state: Self::State,
            parameters: &S,
            arguments: &UpdateArguments<'_, P, S>,
        ) -> Result<Self::State, OptimizerError> {
            let first = self.0.update_groups(groups, state.0, parameters, arguments)?;
            let second = groups.next().unwrap().update(&self.1, state.1, parameters, arguments)?;
            Ok((first, second))
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use pretty_assertions::assert_eq;
    use ryft_core::{Add, Array, ArrayOperation, Mul, Neg, trace};

    use crate::tests::{ArgumentProbe, assert_parity, parity_updates, state_paths};
    use crate::{Adam, Masked, OptimizerValue, Scale, ScaleByBacktrackingLinesearch, ScaleBySchedule, Sgd, Trace};

    use super::*;

    /// Maps the two paths used by [`state_paths`] to the group names `weights` and `bias`.
    fn leaf_name(path: &ParameterPath) -> String {
        if path == &ParameterPath::root().key("weights") { "weights" } else { "bias" }.to_string()
    }

    #[test]
    fn test_partition_new() {
        let partition = Partition::new(leaf_name, "weights", Trace::new(0.5).unwrap());
        assert_eq!(partition.group_labels(), &["weights".to_string()]);
        assert_eq!(&partition.groups().0, &Trace::new(0.5).unwrap());
        assert_eq!(partition.label(&ParameterPath::root().key("weights")), "weights");
    }

    #[test]
    fn test_partition_selective() {
        // The frozen leaf `$.0` gets a zero update, and the scaling is applied to the trained leaf `$.1`.
        let partition =
            Partition::selective(Scale::new(2.0).unwrap(), |path| path == &ParameterPath::root().tuple_index(0));
        assert_eq!(partition.group_labels(), &["train".to_string(), "freeze".to_string()]);

        let parameters = (Array::scalar(1.0f32).unwrap(), Array::scalar(2.0f32).unwrap());
        let gradients = (Array::scalar(3.0f32).unwrap(), Array::scalar(4.0f32).unwrap());
        let state = partition.initialize(&parameters).unwrap();
        let (updates, _) = partition.update(gradients, state, &parameters, &UpdateArguments::new()).unwrap();
        assert_eq!(updates, (Array::scalar(0f32).unwrap(), Array::scalar(8.0f32).unwrap()));
    }

    #[test]
    fn test_partition_selective_reference_values() {
        // Optax 9ecde04b: `optax.transforms.selective_transform(optax.adam(0.1),`
        // `freeze_mask={'bias': True, 'weights': False})`.
        const EXPECTED: [[f32; 9]; 4] = [
            [0.0, 0.0, 0.0, -0.09999934, 0.09999933, -0.09999933, 0.09999933, -0.09999933, 0.09999933],
            [0.0, 0.0, 0.0, -0.09321702, -0.04941849, 0.036609985, 0.040021453, -0.03456023, 0.020361768],
            [0.0, 0.0, 0.0, -0.047980227, -0.047713544, -0.025381634, -0.015380538, -0.05955345, 0.024689391],
            [0.0, 0.0, 0.0, -0.05051261, 0.011251225, -0.025295947, 0.034904275, -0.063364856, -0.0042764237],
        ];

        let optimizer = Partition::selective(Adam::new(0.1), |path| path == &ParameterPath::root().key("bias"));
        assert_parity(&parity_updates(&optimizer), &EXPECTED);
    }

    #[test]
    fn test_partition_with_group() {
        let partition = Partition::new(leaf_name, "weights", Trace::new(0.5).unwrap())
            .with_group("bias", Scale::new(2.0).unwrap())
            .unwrap();
        assert_eq!(partition.group_labels(), &["weights".to_string(), "bias".to_string()]);
        assert_eq!(&partition.groups().1, &Scale::new(2.0).unwrap());

        assert!(matches!(
            partition.with_group("bias", Scale::new(3.0).unwrap()),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "the label `bias` already has an optimizer",
        ));
    }

    #[test]
    fn test_partition_debug() {
        let partition = Partition::new(leaf_name, "weights", Scale::new(2.0).unwrap());
        assert_eq!(
            format!("{partition:?}"),
            "Partition { group_labels: [\"weights\"], groups: (Scale { factor: 2.0 },), .. }",
        );
    }

    #[test]
    fn test_partition_initialize() {
        // Each optimizer holds statistics only for leaves carrying its label.
        let partition = Partition::new(leaf_name, "weights", Trace::new(0.5).unwrap())
            .with_group("bias", Trace::new(0.9).unwrap())
            .unwrap();
        assert_eq!(
            state_paths(&partition),
            vec!["$.inner_states.0.trace[\"weights\"]", "$.inner_states.1.trace[\"bias\"]"],
        );

        // Every label needs an optimizer.
        let partition = Partition::new(leaf_name, "weights", Trace::new(0.5).unwrap());
        let bias = BTreeMap::from([("bias", Array::scalar(1f32).unwrap())]);
        assert!(matches!(
            partition.initialize(&bias),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "the leaf at `$[\"bias\"]` has the label `bias`, which has no optimizer. \
                               Registered labels are `weights`",
        ));
    }

    #[test]
    fn test_partition_initialize_empty_counted_group() {
        let partition = Partition::new(leaf_name, "weights", Trace::new(0.5).unwrap())
            .with_group("unused", ScaleBySchedule::new(1.0))
            .unwrap();
        let parameters = BTreeMap::from([("weights", Array::scalar(1f32).unwrap())]);

        assert!(matches!(
            partition.initialize(&parameters),
            Err(OptimizerError::StructureMismatch { message })
                if message == "`ScaleBySchedule` requires at least one parameter to create its step count",
        ));
    }

    #[test]
    fn test_partition_update() {
        // The outer groups scale `$.0` by 2 and `$.2` by −1. The middle group receives a gradient of 1 twice, so the
        // trace for `$.1` grows from 1 to `1 + 0.5 · 1 = 1.5`.
        let partition = Partition::new(ParameterPath::to_string, "$.0", Scale::new(2.0).unwrap())
            .with_group("$.1", Trace::new(0.5).unwrap())
            .unwrap()
            .with_group("$.2", Scale::new(-1.0).unwrap())
            .unwrap();
        let parameters =
            (Array::scalar(0.0f32).unwrap(), Array::scalar(0.0f32).unwrap(), Array::scalar(0.0f32).unwrap());
        let gradients =
            (Array::scalar(1.0f32).unwrap(), Array::scalar(1.0f32).unwrap(), Array::scalar(1.0f32).unwrap());
        let arguments = UpdateArguments::new();

        let state = partition.initialize(&parameters).unwrap();
        assert_eq!(
            state.named_parameters().map(|(path, _)| path.to_string()).collect::<Vec<_>>(),
            vec!["$.inner_states.0.1.trace.1"],
        );

        let (updates, state) = partition.update(gradients.clone(), state, &parameters, &arguments).unwrap();
        assert_eq!(
            updates,
            (Array::scalar(2.0f32).unwrap(), Array::scalar(1.0f32).unwrap(), Array::scalar(-1.0f32).unwrap()),
        );

        let (updates, state) = partition.update(gradients, state, &parameters, &arguments).unwrap();
        let ((_, momentum), _) = state.inner_states();
        let key = ParameterPath::root().tuple_index(1);
        assert_eq!(momentum.trace().get(&key), Some(&updates.1));
        assert_eq!(
            updates,
            (Array::scalar(2.0f32).unwrap(), Array::scalar(1.5f32).unwrap(), Array::scalar(-1.0f32).unwrap()),
        );
    }

    #[test]
    fn test_partition_update_unknown_label() {
        let partition = Partition::new(leaf_name, "weights", Trace::new(0.5).unwrap());
        let weights = BTreeMap::from([("weights", Array::scalar(1f32).unwrap())]);
        let bias = BTreeMap::from([("bias", Array::scalar(1f32).unwrap())]);
        let state = partition.initialize(&weights).unwrap();

        assert!(matches!(
            partition.update(bias.clone(), state, &bias, &UpdateArguments::new()),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "the leaf at `$[\"bias\"]` has the label `bias`, which has no optimizer. \
                               Registered labels are `weights`",
        ));
    }

    #[test]
    fn test_partition_update_nested_labels() {
        // A nested partition sees original paths. It labels each parameter only once per call.
        let calls = Arc::new(AtomicUsize::new(0));
        let counter = calls.clone();
        let partition = Partition::new(
            move |path| {
                counter.fetch_add(1, Ordering::Relaxed);
                leaf_name(path)
            },
            "weights",
            Scale::new(2.0).unwrap(),
        )
        .with_group("bias", SetToZero)
        .unwrap();
        let masked = Masked::new(partition, |_| true);
        let parameters =
            BTreeMap::from([("bias", Array::scalar(1f32).unwrap()), ("weights", Array::scalar(2f32).unwrap())]);
        let state = masked.initialize(&parameters).unwrap();
        assert_eq!(calls.load(Ordering::Relaxed), 2);

        let (updates, _) = masked.update(parameters.clone(), state, &parameters, &UpdateArguments::new()).unwrap();
        assert_eq!(calls.load(Ordering::Relaxed), 4);
        assert_eq!(updates["weights"], Array::scalar(4f32).unwrap());
        assert_eq!(updates["bias"], Array::scalar(0f32).unwrap());
    }

    #[test]
    fn test_partition_update_arguments() {
        // The probe sees only the gradient 20 for `$.1`. It receives the full objective value 0.5 and evaluates `1 + 2`
        // on both parameters.
        let partition = Partition::selective(ArgumentProbe, |path| path == &ParameterPath::root().tuple_index(0));
        let parameters = (Array::scalar(1.0f32).unwrap(), Array::scalar(2.0f32).unwrap());
        let value = Array::scalar(0.5f32).unwrap();
        let argument_gradients = (Array::scalar(10.0f32).unwrap(), Array::scalar(20.0f32).unwrap());
        let arguments = UpdateArguments::new()
            .with_value(&value)
            .with_gradients(&argument_gradients)
            .with_objective(&|parameters| Ok(Add::add(&parameters.0, &parameters.1)?));

        let state = partition.initialize(&parameters).unwrap();
        let (updates, _) = partition.update(parameters.clone(), state, &parameters, &arguments).unwrap();
        assert_eq!(updates, (Array::scalar(0f32).unwrap(), Array::scalar(23.5f32).unwrap()));
    }

    #[test]
    fn test_partition_update_staged_backtracking() {
        fn objective<P: OptimizerValue>((bias, weight): &(P, P)) -> Result<P, OptimizerError> {
            let sum = Add::add(bias, weight)?;
            Ok(Mul::mul(&sum, &sum)?)
        }

        // With bias fixed at 3, a step of 1 gives the original objective value. Halving the step takes the sum to zero.
        let search = ScaleByBacktrackingLinesearch::new(3).with_decrease_factor(0.5).unwrap();
        let weight_path = ParameterPath::root().tuple_index(1);
        let masked = Masked::new(search, move |path| path == &weight_path);
        let partition = Partition::selective(masked, |path| path == &ParameterPath::root().tuple_index(0));
        let parameters = (Array::scalar(3f32).unwrap(), Array::scalar(1f32).unwrap());
        let state = partition.initialize(&parameters).unwrap();

        let (_, program) = trace(
            |(parameters, state)| {
                let sum = Add::add(&parameters.0, &parameters.1)?;
                let gradient = Add::add(&sum, &sum)?;
                let direction = (gradient.clone(), Neg::neg(&gradient)?);
                let gradients = (gradient.clone(), gradient);
                let value = objective(&parameters)?;
                let arguments =
                    UpdateArguments::new().with_value(&value).with_gradients(&gradients).with_objective(&objective);
                Ok(partition.update(direction, state, &parameters, &arguments)?)
            },
            (parameters.clone(), state.clone()),
        )
        .unwrap();
        assert!(
            program
                .instructions()
                .iter()
                .any(|instruction| matches!(instruction.operation(), ArrayOperation::While(_)))
        );

        let (updates, state) = program.interpret((parameters, state)).unwrap();
        assert_eq!(updates, (Array::scalar(0f32).unwrap(), Array::scalar(-4f32).unwrap()));
        let (masked_state, ()) = state.inner_states();
        let search_state = masked_state.inner_state();
        assert_eq!(search_state.value(), &Array::scalar(0f32).unwrap());
        assert_eq!(search_state.info().linesearch_step_count(), &Array::scalar(2i32).unwrap());
    }

    #[test]
    fn test_partition_update_reference_values() {
        // Optax 9ecde04b: `optax.partition({'a': optax.sgd(0.1, momentum=0.9), 'b': optax.adam(0.05)},`
        // `{'bias': 'b', 'weights': 'a'})`.
        const EXPECTED: [[f32; 9]; 4] = [
            [
                -0.049999665,
                0.049999665,
                -0.049999665,
                -0.040000003,
                0.010000001,
                -0.020000001,
                0.030000001,
                -0.05,
                0.060000002,
            ],
            [
                -0.013316716,
                -0.0081365295,
                -0.043552753,
                -0.056,
                -0.021000002,
                0.022000002,
                0.017000003,
                -0.024999999,
                0.019000003,
            ],
            [
                -0.033524904,
                0.0035256834,
                -0.011361218,
                -0.0354,
                -0.0239,
                -0.025199998,
                -0.009699999,
                -0.0625,
                0.027100002,
            ],
            [-0.03868749, -0.009237449, 0.013068931, -0.04186, 0.008490003, -0.027679998, 0.03627, -0.07625, -0.00561],
        ];

        let optimizer = Partition::new(
            |path| if path == &ParameterPath::root().key("weights") { "a" } else { "b" }.to_string(),
            "a",
            Sgd::new(0.1).with_momentum(0.9).unwrap(),
        )
        .with_group("b", Adam::new(0.05))
        .unwrap();
        assert_parity(&parity_updates(&optimizer), &EXPECTED);
    }
}
