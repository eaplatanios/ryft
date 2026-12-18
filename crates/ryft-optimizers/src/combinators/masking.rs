//! Apply an optimizer to part of a model and pass the remaining updates through unchanged.
//!
//! [`Masked`] selects parameters by path and collects them in a [`SelectedLeaves`] map. The wrapped optimizer sees only
//! that map, so it keeps statistics only for the selected leaves. Each [`LeafPath`] key records where the result
//! belongs in the original model.
//!
//! [`Freeze`] wraps [`SetToZero`] to zero the selected updates. Place it last in a chain if later transformations such
//! as weight decay could change a zero update.

use std::collections::btree_map::{Entry, IntoIter, IntoValues, Iter, IterMut, Values, ValuesMut};
use std::collections::{BTreeMap, HashSet};
use std::fmt::{Debug, Display};
use std::iter::Map;
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::sync::Arc;

use ryft_core::{Parameter, ParameterError, ParameterPath, Parameterized, ParameterizedFamily, Placeholder};

use crate::macros::parameterized_state;
use crate::{Optimizer, OptimizerError, SetToZero, UpdateArguments, validate_leaf_count, validate_path};

// TODO(eaplatanios): Review this module.

/// The original [`ParameterPath`] of a leaf in a [`SelectedLeaves`] map. [`Masked`] uses the path as the key so that a
/// statistic can be traced back to its parameter. Both [`Debug`] and [`Display`] print the path as it appears in the
/// model, for example `$.weights`.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LeafPath(ParameterPath);

impl LeafPath {
    /// Creates a new [`LeafPath`] for the leaf at `path`.
    #[inline]
    pub fn new(path: ParameterPath) -> Self {
        Self(path)
    }

    /// Returns the path of the leaf that this key refers to.
    #[inline]
    pub fn path(&self) -> &ParameterPath {
        &self.0
    }
}

impl Debug for LeafPath {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

impl Display for LeafPath {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

/// Parameters or gradients that [`Masked`] or [`Partition`](crate::Partition) passes to one optimizer. The map visits
/// leaves in [`LeafPath`] order, which can differ from their order in the original model.
///
/// Each key stores a complete path. [`Parameterized`] exposes the segments of that path directly so nested masks,
/// decay rules and dimension selectors can inspect exactly the paths of the original model. A plain [`BTreeMap`]
/// would format the entire key as a single map segment.
///
/// Collect `(LeafPath, parameter)` pairs to build a selection. As with [`BTreeMap`], collecting duplicate keys
/// keeps one value. [`Masked`] and [`Partition`](crate::Partition) reject duplicate selected paths before updating.
///
/// # Loading Earlier Checkpoints
///
/// Selected statistics now use the original model path as a suffix. For example, `$.inner_state.trace[$.weights]`
/// becomes `$.inner_state.trace.weights`. A selected root parameter contributes no suffix. For each affected
/// statistic, rebuild the old key from the typed suffix, wrapping it once for each enclosing selection in the old
/// optimizer. Leave unrelated names, including step counts, unchanged.
///
/// This example restores the trace of two nested masks. With `ryft-checkpoints`, pass the same closure to
/// `ryft_checkpoints::ParameterizedOptions::with_names` to map requested paths to stored names when loading.
/// Verify that the masks still select the same parameters before resuming the run.
///
/// ```rust
/// use std::collections::BTreeMap;
///
/// use ryft_core::{Array, ParameterPath, Parameterized};
/// use ryft_optimizers::{LeafPath, Masked, MaskedState, Optimizer, Trace, UpdateArguments};
///
/// # fn main() -> Result<(), ryft_optimizers::OptimizerError> {
/// let prefix = ParameterPath::root().field("inner_state").field("inner_state").field("trace");
/// let stored_name = move |path: &ParameterPath| {
///     if !prefix.is_prefix_of(path) {
///         return path.to_string();
///     }
///
///     let suffix = path
///         .segments()
///         .skip(prefix.len())
///         .cloned()
///         .fold(ParameterPath::root(), ParameterPath::with_segment);
///     let outer = ParameterPath::root().key(LeafPath::new(suffix));
///     prefix.clone().key(LeafPath::new(outer)).to_string()
/// };
///
/// let optimizer = Masked::new(Masked::new(Trace::new(0.5)?, |_| true), |_| true);
/// let root = optimizer.initialize(&Array::scalar(0f32)?)?;
/// assert_eq!(stored_name(&root.parameter_paths().next().unwrap()), "$.inner_state.inner_state.trace[$[$]]");
///
/// let parameters = (Array::scalar(0f32)?,);
/// let state = optimizer.initialize(&parameters)?;
/// let path = state.parameter_paths().next().unwrap();
/// let checkpoint = BTreeMap::from([("$.inner_state.inner_state.trace[$[$.0]]", Array::scalar(4f32)?)]);
/// let trace = checkpoint[stored_name(&path).as_str()].clone();
/// let restored = MaskedState::from_named_parameters(state.parameter_structure(), [(path, trace)])?;
/// let (updates, _) = optimizer.update(parameters.clone(), restored, &parameters, &UpdateArguments::new())?;
/// assert_eq!(updates.0, Array::scalar(2f32)?);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SelectedLeaves<P>(BTreeMap<LeafPath, P>);

impl<P> SelectedLeaves<P> {
    /// Creates an empty selection.
    pub fn new() -> Self {
        Self(BTreeMap::new())
    }

    /// Inserts one selected parameter, rejecting ambiguous paths before they overwrite a parameter.
    pub(super) fn insert_parameter(&mut self, path: LeafPath, parameter: &P) -> Result<(), OptimizerError>
    where
        P: Clone,
    {
        match self.entry(path) {
            Entry::Vacant(entry) => {
                entry.insert(parameter.clone());
                Ok(())
            }
            Entry::Occupied(entry) => {
                Err(ParameterError::DuplicateParameterPaths { paths: vec![entry.key().to_string()] }.into())
            }
        }
    }
}

impl<P> Default for SelectedLeaves<P> {
    fn default() -> Self {
        Self::new()
    }
}

impl<P> Deref for SelectedLeaves<P> {
    type Target = BTreeMap<LeafPath, P>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<P> DerefMut for SelectedLeaves<P> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl<P> FromIterator<(LeafPath, P)> for SelectedLeaves<P> {
    fn from_iter<I: IntoIterator<Item = (LeafPath, P)>>(parameters: I) -> Self {
        Self(parameters.into_iter().collect())
    }
}

impl<P> IntoIterator for SelectedLeaves<P> {
    type Item = (LeafPath, P);
    type IntoIter = IntoIter<LeafPath, P>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

impl<'a, P> IntoIterator for &'a SelectedLeaves<P> {
    type Item = (&'a LeafPath, &'a P);
    type IntoIter = Iter<'a, LeafPath, P>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a, P> IntoIterator for &'a mut SelectedLeaves<P> {
    type Item = (&'a LeafPath, &'a mut P);
    type IntoIter = IterMut<'a, LeafPath, P>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

impl<P: Parameter> ParameterizedFamily<P> for SelectedLeaves<Placeholder> {
    type To = SelectedLeaves<P>;
}

impl<P: Parameter> Parameterized<P> for SelectedLeaves<P> {
    type Family = SelectedLeaves<Placeholder>;
    type To<T: Parameter> = SelectedLeaves<T>;
    type ParameterStructure = SelectedLeaves<Placeholder>;
    type ParameterIterator<'t, T: 't + Parameter>
        = Values<'t, LeafPath, T>
    where
        Self: 't;
    type ParameterIteratorMut<'t, T: 't + Parameter>
        = ValuesMut<'t, LeafPath, T>
    where
        Self: 't;
    type ParameterIntoIterator<T: Parameter> = IntoValues<LeafPath, T>;
    type NamedParameterIterator<'t, T: 't + Parameter>
        = Map<Iter<'t, LeafPath, T>, fn((&'t LeafPath, &'t T)) -> (ParameterPath, &'t T)>
    where
        Self: 't;
    type NamedParameterIteratorMut<'t, T: 't + Parameter>
        = Map<IterMut<'t, LeafPath, T>, fn((&'t LeafPath, &'t mut T)) -> (ParameterPath, &'t mut T)>
    where
        Self: 't;
    type NamedParameterIntoIterator<T: Parameter> = Map<IntoIter<LeafPath, T>, fn((LeafPath, T)) -> (ParameterPath, T)>;

    fn parameter_count(&self) -> usize {
        self.len()
    }

    fn parameter_structure(&self) -> Self::ParameterStructure {
        self.keys().map(|key| (key.clone(), Placeholder)).collect()
    }

    fn parameters(&self) -> Self::ParameterIterator<'_, P> {
        self.values()
    }

    fn parameters_mut(&mut self) -> Self::ParameterIteratorMut<'_, P> {
        self.values_mut()
    }

    fn into_parameters(self) -> Self::ParameterIntoIterator<P> {
        self.0.into_values()
    }

    fn named_parameters(&self) -> Self::NamedParameterIterator<'_, P> {
        self.iter().map(|(key, parameter)| (key.0.clone(), parameter))
    }

    fn named_parameters_mut(&mut self) -> Self::NamedParameterIteratorMut<'_, P> {
        self.iter_mut().map(|(key, parameter)| (key.0.clone(), parameter))
    }

    fn into_named_parameters(self) -> Self::NamedParameterIntoIterator<P> {
        self.0.into_iter().map(|(key, parameter)| (key.0, parameter))
    }

    fn paths(&self) -> Vec<ParameterPath> {
        // Shared ancestors occur once, even when their leaves are separated in map order.
        let mut paths = vec![ParameterPath::root()];
        let mut visited = HashSet::new();
        for key in self.keys() {
            let mut path = ParameterPath::root();
            for segment in key.path().segments() {
                path = path.with_segment(segment.clone());
                if visited.insert(path.clone()) {
                    paths.push(path.clone());
                }
            }
        }
        paths
    }

    fn from_parameters_with_remainder<I: Iterator<Item = P>>(
        structure: Self::ParameterStructure,
        parameters: &mut I,
    ) -> Result<Self, ParameterError> {
        let expected_count = structure.len();
        let mut selected = Self::new();
        for key in structure.0.into_keys() {
            let parameter =
                parameters.next().ok_or(ParameterError::MissingParameters { expected_count, paths: None })?;
            selected.insert(key, parameter);
        }
        Ok(selected)
    }
}

parameterized_state! {
    /// State of the optimizer inside [`Masked`], initialized from the [`SelectedLeaves`] map. The prefix
    /// `$.inner_state` identifies the wrapped state. For example, `$.inner_state.trace.weights` holds the trace for
    /// `$.weights`.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct MaskedState<P, S> with family MaskedStateFamily and marker leaf {
        /// State of the wrapped optimizer for the selected leaves.
        inner_state: S,
    }
}

impl<P: Parameter, S> MaskedState<P, S> {
    /// Returns the state of the wrapped optimizer for the selected leaves.
    #[inline]
    pub fn inner_state(&self) -> &S {
        &self.inner_state
    }
}

/// Applies `inner` only to leaves whose [`ParameterPath`] satisfies the mask. All other leaves keep their incoming
/// updates. To freeze a leaf, send it to [`SetToZero`] with [`Self::freeze`].
///
/// The mask sees the paths from [`Parameterized::named_parameters`]. It must make the same choice for each path at
/// initialization and on every update. If two selected leaves share a path, [`OptimizerError::Parameter`] wraps
/// [`ParameterError::DuplicateParameterPaths`] because their statistics would share one key.
///
/// The inner optimizer receives [`SelectedLeaves`] maps of parameters and gradients. [`MaskedState`] stores statistics
/// only for these leaves. Every nested rule sees the original paths, including a root path. An empty selection
/// fails at initialization if the inner optimizer needs a leaf to create a step count. The inner optimizer validates
/// the shapes of selected arrays. Unselected updates pass through without shape checks until [`crate::apply_updates`].
///
/// If [`UpdateArguments`] includes gradients, the inner optimizer receives only the selected ones. A trial objective
/// still evaluates the whole model. It changes only the selected parameters and holds the others fixed. If it returns
/// gradients, the inner optimizer again receives only the selected ones.
#[derive(Clone)]
pub struct Masked<O> {
    /// Optimizer for the selected leaves.
    inner: O,

    /// Chooses which parameter paths to pass to the inner optimizer.
    mask: Arc<dyn Fn(&ParameterPath) -> bool + Send + Sync>,
}

impl<O> Masked<O> {
    /// Creates a new [`Masked`] that applies `inner` to the leaves whose paths satisfy `mask`.
    #[inline]
    pub fn new<Mask: 'static + Fn(&ParameterPath) -> bool + Send + Sync>(inner: O, mask: Mask) -> Self {
        Self { inner, mask: Arc::new(mask) }
    }

    /// Returns the optimizer for the selected leaves.
    #[inline]
    pub fn inner(&self) -> &O {
        &self.inner
    }

    /// Returns whether the mask selects `path`.
    #[inline]
    pub fn selects(&self, path: &ParameterPath) -> bool {
        (self.mask)(path)
    }

    /// Initializes the wrapped optimizer on the parameters routed to this group.
    pub(super) fn initialize_selected<P: Parameter>(
        &self,
        parameters: &SelectedLeaves<P>,
    ) -> Result<MaskedState<P, O::State<SelectedLeaves<P>>>, OptimizerError>
    where
        O: Optimizer<P>,
    {
        Ok(MaskedState { inner_state: self.inner.initialize(parameters)?, leaf: PhantomData })
    }

    /// Updates one group and writes the result back into the corresponding gradient slots.
    pub(super) fn update_selected<P: Clone + Parameter, S: Parameterized<P>>(
        &self,
        selection: Selection<'_, P>,
        state: MaskedState<P, O::State<SelectedLeaves<P>>>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<MaskedState<P, O::State<SelectedLeaves<P>>>, OptimizerError>
    where
        O: Optimizer<P>,
    {
        let Selection { parameters: selected_parameters, gradients: selected_gradients, destinations } = selection;

        // The objective expects the full model. Rebuild it for each trial with the unselected leaves held fixed.
        let candidate = &|selected: &SelectedLeaves<P>| -> Result<S, OptimizerError> {
            let values = parameters.named_parameters().map(|(path, parameter)| {
                let path = LeafPath(path);
                if selected_parameters.contains_key(&path) {
                    selected.get(&path).cloned().ok_or_else(|| OptimizerError::StructureMismatch {
                        message: format!("expected the selected leaves to contain the leaf at `{path}`"),
                    })
                } else {
                    Ok(parameter.clone())
                }
            });
            Ok(S::from_parameters(parameters.parameter_structure(), values.collect::<Result<Vec<_>, _>>()?)?)
        };

        // Forward only callbacks the caller supplied. Each trial varies just this group's parameters.
        let selected_objective = arguments
            .objective()
            .map(|objective| move |selected: &SelectedLeaves<P>| objective(&candidate(selected)?));
        let selected_value_and_gradient = arguments.value_and_gradient_function().map(|objective| {
            let selection = &selected_parameters;
            move |selected: &SelectedLeaves<P>| {
                let (value, gradients) = objective(&candidate(selected)?)?;
                Ok((value, Self::select(&gradients, |path| selection.contains_key(path))?))
            }
        });
        let selected_argument_gradients = arguments
            .gradients()
            .map(|gradients| Self::select(gradients, |path| selected_parameters.contains_key(path)))
            .transpose()?;

        let mut selected_arguments = UpdateArguments::new();
        if let Some(value) = arguments.value() {
            selected_arguments = selected_arguments.with_value(value);
        }
        if let Some(gradients) = &selected_argument_gradients {
            selected_arguments = selected_arguments.with_gradients(gradients);
        }
        if let Some(objective) = &selected_objective {
            selected_arguments = selected_arguments.with_objective(objective);
        }
        if let Some(objective) = &selected_value_and_gradient {
            selected_arguments = selected_arguments.with_value_and_gradient_function(objective);
        }

        let (mut selected_updates, inner_state) =
            self.inner
                .update(selected_gradients, state.inner_state, &selected_parameters, &selected_arguments)?;
        validate_leaf_count("updates", destinations.len(), selected_updates.len())?;
        for (path, destination) in destinations {
            *destination = selected_updates.remove(&path).ok_or_else(|| OptimizerError::StructureMismatch {
                message: format!("expected the selected leaves to contain the leaf at `{path}`"),
            })?;
        }
        Ok(MaskedState { inner_state, leaf: PhantomData })
    }

    /// Clones the selected parameters and rejects duplicate paths.
    fn select<P: Clone + Parameter, S: Parameterized<P>>(
        structure: &S,
        mask: impl Fn(&LeafPath) -> bool,
    ) -> Result<SelectedLeaves<P>, OptimizerError> {
        let mut selected = SelectedLeaves::new();
        for (path, parameter) in structure.named_parameters() {
            let path = LeafPath(path);
            if mask(&path) {
                selected.insert_parameter(path, parameter)?;
            }
        }
        Ok(selected)
    }
}

impl Masked<SetToZero> {
    /// Creates a new [`Freeze`] that replaces updates with zeros wherever `mask` selects a path and passes all other
    /// updates through unchanged.
    #[inline]
    pub fn freeze<Mask: 'static + Fn(&ParameterPath) -> bool + Send + Sync>(mask: Mask) -> Self {
        Self::new(SetToZero, mask)
    }
}

impl<O: Debug> Debug for Masked<O> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Masks are opaque functions, so they are not rendered.
        formatter.debug_struct("Masked").field("inner", &self.inner).finish_non_exhaustive()
    }
}

impl<P: Clone + Parameter, O: Optimizer<P>> Optimizer<P> for Masked<O> {
    type State<S: Parameterized<P>> = MaskedState<P, O::State<SelectedLeaves<P>>>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let selected = Self::select(parameters, |path| self.selects(path.path()))?;
        self.initialize_selected(&selected)
    }

    fn update<S: Parameterized<P>>(
        &self,
        mut gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let mut selection = Selection::new();
        Selection::route(std::slice::from_mut(&mut selection), &mut gradients, parameters, |path| {
            Ok(self.selects(path).then_some(0))
        })?;

        let state = self.update_selected(selection, state, parameters, arguments)?;
        Ok((gradients, state))
    }
}

/// A [`Masked`] transformation that uses [`SetToZero`] to freeze the selected parameters. Use [`Masked::freeze`] to
/// supply the mask.
pub type Freeze = Masked<SetToZero>;

/// Inputs for one optimizer and the original gradient slots that will receive its updates. Separate destinations
/// let each group run in map order without requiring the model to visit parameters in the same order.
pub(super) struct Selection<'a, P> {
    /// Parameters selected for this group.
    parameters: SelectedLeaves<P>,

    /// Gradients at the selected paths.
    gradients: SelectedLeaves<P>,

    /// Mutable slots in the caller's gradient structure, in the original traversal order.
    destinations: Vec<(LeafPath, &'a mut P)>,
}

impl<'a, P: Clone + Parameter> Selection<'a, P> {
    /// Creates an empty group before routing the parameters.
    pub(super) fn new() -> Self {
        Self { parameters: SelectedLeaves::new(), gradients: SelectedLeaves::new(), destinations: Vec::new() }
    }

    /// Visits both structures once. Each path goes to at most one group and the remaining updates pass through.
    pub(super) fn route<S: Parameterized<P>>(
        groups: &mut [Self],
        gradients: &'a mut S,
        parameters: &S,
        group_index: impl Fn(&ParameterPath) -> Result<Option<usize>, OptimizerError>,
    ) -> Result<(), OptimizerError> {
        validate_leaf_count("parameters", gradients.parameter_count(), parameters.parameter_count())?;
        let pairs = gradients.named_parameters_mut().zip(parameters.named_parameters());
        for (index, ((path, gradient), (actual, parameter))) in pairs.enumerate() {
            validate_path("parameters", index, &path, &actual)?;
            if let Some(group) = group_index(&path)? {
                let selection = &mut groups[group];
                let key = LeafPath(path);
                selection.parameters.insert_parameter(key.clone(), parameter)?;
                selection.gradients.insert(LeafPath(actual), gradient.clone());
                selection.destinations.push((key, gradient));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use pretty_assertions::assert_eq;
    use ryft_core::{Add, Array, Mul, Reduce, ReductionKind};

    use crate::combinators::chain::Chain;
    use crate::tests::{ArgumentProbe, RedactedKey, assert_parity, parity_updates, state_paths};
    use crate::{AdamW, ScaleBySchedule, ScaleByZoomLinesearch, Sgd, Trace};

    use super::*;

    #[test]
    fn test_leaf_path_new() {
        let path = ParameterPath::root().field("weights");
        let leaf_path = LeafPath::new(path.clone());
        assert_eq!(leaf_path.path(), &path);
        assert_eq!(format!("{leaf_path:?}"), "$.weights");
        assert_eq!(leaf_path.to_string(), "$.weights");

        let leaves = HashMap::from([(leaf_path.clone(), 1)]);
        assert_eq!(leaves.get(&LeafPath::new(path)), Some(&1));
        assert_ne!(leaf_path, LeafPath::new(ParameterPath::root().field("bias")));
    }

    #[test]
    fn test_selected_leaves_new() {
        let mut selected = SelectedLeaves::new();
        let root = ParameterPath::root();
        assert_eq!(selected.paths(), vec![root.clone()]);

        selected.insert(LeafPath::new(root.clone()), 7i32);
        assert_eq!(selected.paths(), vec![root.clone()]);
        assert_eq!(selected.parameter_paths().collect::<Vec<_>>(), vec![root]);
    }

    #[test]
    fn test_selected_leaves_from_iter() {
        let first = LeafPath::new(ParameterPath::root().index(0));
        let second = LeafPath::new(ParameterPath::root().index(1));
        let mut selected = SelectedLeaves::from_iter([(second.clone(), 1), (first.clone(), 2)]);
        assert_eq!((&selected).into_iter().collect::<Vec<_>>(), vec![(&first, &2), (&second, &1)]);

        for (_, parameter) in &mut selected {
            *parameter += 1;
        }
        assert_eq!(selected.into_iter().collect::<Vec<_>>(), vec![(first, 3), (second, 2)]);
    }

    #[test]
    fn test_selected_leaves_parameterized() {
        let mut selected = SelectedLeaves::new();
        let parent = ParameterPath::root().field("layer");
        let first = parent.clone().tuple_index(0);
        let other = ParameterPath::root().field("other");
        let second = other.clone().tuple_index(0);
        let third = parent.clone().tuple_index(1);
        selected.insert(LeafPath::new(third.clone()), 3i32);
        selected.insert(LeafPath::new(second.clone()), 2i32);
        selected.insert(LeafPath::new(first.clone()), 1i32);

        // Map order visits the two tuple elements of `layer` on either side of the element of `other`.
        assert_eq!(
            selected.paths(),
            vec![ParameterPath::root(), parent, first.clone(), other, second.clone(), third.clone()],
        );
        assert_eq!(selected.parameter_paths().collect::<Vec<_>>(), vec![first.clone(), second.clone(), third.clone()]);
        assert_eq!(selected.parameters().copied().collect::<Vec<_>>(), vec![1, 2, 3]);

        for (path, parameter) in selected.named_parameters_mut() {
            if path == first {
                *parameter = 4;
            }
        }
        let structure = selected.parameter_structure();
        let named = selected.clone().into_named_parameters().collect::<Vec<_>>();
        assert_eq!(named, vec![(first, 4), (second, 2), (third, 3)]);
        assert_eq!(SelectedLeaves::from_named_parameters(structure.clone(), named), Ok(selected));
        assert_eq!(
            SelectedLeaves::from_parameters(structure, [1i32]),
            Err(ParameterError::MissingParameters { expected_count: 3, paths: None }),
        );
    }

    #[test]
    fn test_masked_new() {
        let masked = Masked::new(Trace::new(0.5).unwrap(), |path| path == &ParameterPath::root().tuple_index(1));
        assert_eq!(masked.inner(), &Trace::new(0.5).unwrap());
        assert!(masked.selects(&ParameterPath::root().tuple_index(1)));
        assert!(!masked.selects(&ParameterPath::root().tuple_index(0)));
    }

    #[test]
    fn test_masked_debug() {
        let masked = Masked::new(Trace::new(0.5).unwrap(), |_| true);
        assert_eq!(
            format!("{masked:?}"),
            "Masked { inner: Trace { decay: 0.5, nesterov: false, accumulator_data_type: None }, .. }",
        );
    }

    #[test]
    fn test_masked_freeze() {
        // Frozen leaves get zero updates and all other updates pass through unchanged.
        let freeze = Masked::freeze(|path| path == &ParameterPath::root().tuple_index(0));
        let parameters = (Array::scalar(1.0f32).unwrap(), Array::scalar(2.0f32).unwrap());
        let gradients = (Array::scalar(3.0f32).unwrap(), Array::scalar(4.0f32).unwrap());
        let state = freeze.initialize(&parameters).unwrap();
        assert_eq!(state.named_parameters().count(), 0);

        let (updates, _) = freeze.update(gradients, state, &parameters, &UpdateArguments::new()).unwrap();
        assert_eq!(updates, (Array::scalar(0f32).unwrap(), Array::scalar(4.0f32).unwrap()));
    }

    #[test]
    fn test_masked_freeze_reference_trajectory() {
        // Optax 9ecde04b: `optax.chain(optax.sgd(0.1), optax.transforms.freeze({'bias': True, 'weights': False}))`.
        const EXPECTED: [[f32; 9]; 4] = [
            [0.0, 0.0, 0.0, -0.040000003, 0.010000001, -0.020000001, 0.030000001, -0.05, 0.060000002],
            [0.0, 0.0, 0.0, -0.020000001, -0.030000001, 0.040000003, -0.010000001, 0.020000001, -0.035],
            [0.0, 0.0, 0.0, 0.015000001, -0.0050000004, -0.044999998, -0.025, -0.040000003, 0.010000001],
            [0.0, 0.0, 0.0, -0.010000001, 0.030000001, -0.0050000004, 0.044999998, -0.020000001, -0.030000001],
        ];

        let optimizer = Chain::new(Sgd::new(0.1), Masked::freeze(|path| path == &ParameterPath::root().key("bias")));
        assert_parity(&parity_updates(&optimizer), &EXPECTED);
    }

    #[test]
    fn test_masked_initialize() {
        // The state of the wrapped optimizer holds statistics for the selected leaves only, named by their paths.
        let masked = Masked::new(Trace::new(0.5).unwrap(), |path| path == &ParameterPath::root().key("weights"));
        assert_eq!(state_paths(&masked), vec!["$.inner_state.trace[\"weights\"]"]);

        let masked = Masked::new(ScaleBySchedule::new(1.0f64), |_| false);
        assert!(matches!(
            masked.initialize(&vec![Array::scalar(1.0f32).unwrap()]),
            Err(OptimizerError::StructureMismatch { message })
                if message == "`ScaleBySchedule` requires at least one parameter to create its step count",
        ));
    }

    #[test]
    fn test_masked_initialize_duplicate_paths() {
        let masked = Masked::new(Trace::new(0.5).unwrap(), |_| true);
        let parameters = BTreeMap::from([
            (RedactedKey::First, Array::scalar(1f32).unwrap()),
            (RedactedKey::Second, Array::scalar(2f32).unwrap()),
        ]);
        assert_eq!(
            masked.initialize(&parameters),
            Err(OptimizerError::Parameter(ParameterError::DuplicateParameterPaths {
                paths: vec!["$[[private]]".to_string()],
            })),
        );
    }

    #[test]
    fn test_masked_update() {
        // Only `$.1` accumulates momentum. Gradients 2 and 1 give traces 2 and `1 + 0.5 · 2 = 2`, while the gradients
        // of `$.0` pass through unchanged.
        let masked = Masked::new(Trace::new(0.5).unwrap(), |path| path == &ParameterPath::root().tuple_index(1));
        let parameters = (Array::vector(vec![0.0f32, 0.0]).unwrap(), Array::scalar(0.0f32).unwrap());
        let arguments = UpdateArguments::new();
        let state = masked.initialize(&parameters).unwrap();

        let gradients = (Array::vector(vec![1.0f32, -1.0]).unwrap(), Array::scalar(2.0f32).unwrap());
        let (updates, state) = masked.update(gradients, state, &parameters, &arguments).unwrap();
        assert_eq!(updates, (Array::vector(vec![1.0f32, -1.0]).unwrap(), Array::scalar(2.0f32).unwrap()));
        assert_eq!(
            state.inner_state().trace().named_parameters().collect::<Vec<_>>(),
            vec![(ParameterPath::root().tuple_index(1), &Array::scalar(2.0f32).unwrap())],
        );

        let gradients = (Array::vector(vec![3.0f32, 4.0]).unwrap(), Array::scalar(1.0f32).unwrap());
        let (updates, _) = masked.update(gradients, state, &parameters, &arguments).unwrap();
        assert_eq!(updates, (Array::vector(vec![3.0f32, 4.0]).unwrap(), Array::scalar(2.0f32).unwrap()));

        // The wrapped optimizer must reject state initialized for a different set of paths.
        let state = masked.initialize(&parameters).unwrap();
        let gradients = (Array::vector(vec![1.0f32, -1.0]).unwrap(), (Array::scalar(2.0f32).unwrap(),));
        let parameters = (Array::vector(vec![0.0f32, 0.0]).unwrap(), (Array::scalar(0.0f32).unwrap(),));
        assert!(matches!(
            masked.update(gradients, state, &parameters, &UpdateArguments::new()),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected the leaf count of `trace` to be 0 but got 1",
        ));
    }

    #[test]
    fn test_masked_update_nested_decay() {
        // The outer mask selects every leaf. The inner mask excludes the bias, and AdamW decays only the weight.
        let optimizer = AdamW::new(1.0)
            .with_weight_decay(0.25)
            .unwrap()
            .with_weight_decay_mask(|path| path == &ParameterPath::root().tuple_index(0));
        let inner = Masked::new(optimizer, |path| path != &ParameterPath::root().tuple_index(1));
        let masked = Masked::new(inner, |_| true);
        let parameters = (Array::scalar(4f32).unwrap(), Array::scalar(2f32).unwrap());
        let gradients = (Array::scalar(0f32).unwrap(), Array::scalar(3f32).unwrap());
        let state = masked.initialize(&parameters).unwrap();

        let (updates, _) = masked.update(gradients, state, &parameters, &UpdateArguments::new()).unwrap();
        assert_eq!(updates, (Array::scalar(-1f32).unwrap(), Array::scalar(3f32).unwrap()));
    }

    #[test]
    fn test_masked_update_arguments() {
        // The probe sees only the original gradient 20 for `$.1`, but the objective still sees both parameters. The
        // probe returns `20 + 0.5 + (1 + 2) = 23.5` and the gradient for `$.0` passes through.
        let masked = Masked::new(ArgumentProbe, |path| path == &ParameterPath::root().tuple_index(1));
        let parameters = (Array::scalar(1.0f32).unwrap(), Array::scalar(2.0f32).unwrap());
        let gradients = (Array::scalar(5.0f32).unwrap(), Array::scalar(6.0f32).unwrap());
        let value = Array::scalar(0.5f32).unwrap();
        let argument_gradients = (Array::scalar(10.0f32).unwrap(), Array::scalar(20.0f32).unwrap());
        let arguments = UpdateArguments::new()
            .with_value(&value)
            .with_gradients(&argument_gradients)
            .with_objective(&|parameters| Ok(Add::add(&parameters.0, &parameters.1)?));

        let state = masked.initialize(&parameters).unwrap();
        let (updates, _) = masked.update(gradients.clone(), state, &parameters, &arguments).unwrap();
        assert_eq!(updates, (Array::scalar(5.0f32).unwrap(), Array::scalar(23.5f32).unwrap()));

        // Missing arguments stay missing for the wrapped optimizer.
        let state = masked.initialize(&parameters).unwrap();
        assert!(matches!(
            masked.update(gradients, state, &parameters, &UpdateArguments::new()),
            Err(OptimizerError::MissingArgument { message })
                if message == "`ArgumentProbe` requires the `value` update argument, which was not provided",
        ));
    }

    #[test]
    fn test_masked_update_duplicate_argument_paths() {
        let masked = Masked::new(ArgumentProbe, |_| true);
        let parameters = BTreeMap::from([(RedactedKey::First, Array::scalar(1f32).unwrap())]);
        let state = masked.initialize(&parameters).unwrap();

        // Only the argument gradients contain two keys that render as the same path.
        let mut gradients = parameters.clone();
        gradients.insert(RedactedKey::Second, Array::scalar(2f32).unwrap());
        let arguments = UpdateArguments::new().with_gradients(&gradients);
        assert_eq!(
            masked.update(parameters.clone(), state, &parameters, &arguments),
            Err(OptimizerError::Parameter(ParameterError::DuplicateParameterPaths {
                paths: vec!["$[[private]]".to_string()],
            })),
        );
    }

    #[test]
    fn test_masked_update_value_and_gradient_function() {
        // The objective `f(x) = x₀² + x₁₁² + x₁₂²` includes the fixed scalar `$.0`. Only the vector `$.1` varies during
        // the search. A step of 0.5 along `−∇f = (−2, −4)` takes that vector to zero. The update for `$.0` passes
        // through unchanged.
        let masked =
            Masked::new(ScaleByZoomLinesearch::new(20).unwrap(), |path| path == &ParameterPath::root().tuple_index(1));
        let parameters = (Array::scalar(3.0f32).unwrap(), Array::vector(vec![1.0f32, 2.0]).unwrap());

        let objective = |parameters: &(Array, Array)| -> Result<(Array, (Array, Array)), OptimizerError> {
            let value = Add::add(
                &Mul::mul(&parameters.0, &parameters.0)?,
                &Mul::mul(&parameters.1, &parameters.1)?.reduce(&[0], ReductionKind::Sum)?,
            )?;
            let two = Array::scalar(2.0f32)?;
            Ok((value, (Mul::mul(&two, &parameters.0)?, Mul::mul(&Array::vector(vec![2.0f32, 2.0])?, &parameters.1)?)))
        };
        let (value, gradients) = objective(&parameters).unwrap();
        let arguments = UpdateArguments::new()
            .with_value(&value)
            .with_gradients(&gradients)
            .with_value_and_gradient_function(&objective);

        let direction = (Array::scalar(7.0f32).unwrap(), Array::vector(vec![-2.0f32, -4.0]).unwrap());
        let state = masked.initialize(&parameters).unwrap();
        let (updates, state) = masked.update(direction, state, &parameters, &arguments).unwrap();
        assert_eq!(updates, (Array::scalar(7.0f32).unwrap(), Array::vector(vec![-1.0f32, -2.0]).unwrap()));
        assert_eq!(state.inner_state().learning_rate(), &Array::scalar(0.5f32).unwrap());
    }

    #[test]
    fn test_masked_update_reference_values() {
        // Optax 9ecde04b: `optax.masked(optax.sgd(0.1, momentum=0.9), {'bias': False, 'weights': True})`. The leaves
        // that are not selected keep their gradients as updates.
        const EXPECTED: [[f32; 9]; 4] = [
            [0.1, -0.2, 0.3, -0.040000003, 0.010000001, -0.020000001, 0.030000001, -0.05, 0.060000002],
            [-0.05, 0.25, 0.1, -0.056, -0.021000002, 0.022000002, 0.017000003, -0.024999999, 0.019000003],
            [0.3, -0.1, -0.2, -0.0354, -0.0239, -0.025199998, -0.009699999, -0.0625, 0.027100002],
            [0.2, 0.15, -0.35, -0.04186, 0.008490003, -0.027679998, 0.03627, -0.07625, -0.00561],
        ];

        let optimizer = Masked::new(Sgd::new(0.1).with_momentum(0.9).unwrap(), |path| {
            path == &ParameterPath::root().key("weights")
        });
        assert_parity(&parity_updates(&optimizer), &EXPECTED);
    }
}
