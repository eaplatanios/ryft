//! Apply an optimizer to selected parameters and pass the remaining updates through unchanged.
//!
//! [`Masked`] selects parameters by path and collects them in a [`SelectedParameters`] map. The wrapped optimizer sees
//! only that map and keeps statistics just for those parameters. Each [`ParameterPath`] key records where the result
//! belongs in the original structure.
//!
//! [`Freeze`] wraps [`SetToZero`] to zero the selected updates. Place it last in a chain if later transformations such
//! as weight decay could change a zero update.

use std::collections::HashSet;
use std::fmt::{Debug, Formatter, Result as FormattingResult};
use std::hash::{Hash, Hasher};
use std::iter::Map;
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::slice::from_mut;
use std::sync::Arc;

use indexmap::IndexMap;
use indexmap::map::{Entry, IntoIter, IntoValues, Iter, IterMut, Values, ValuesMut};

use ryft_core::{Parameter, ParameterError, ParameterPath, Parameterized, ParameterizedFamily, Placeholder};
use ryft_macros::Parameterized;

use crate::{Optimizer, OptimizerError, SetToZero, UpdateContext, validate_parameter_count, validate_path};

/// Parameters, updates or gradients that [`Masked`] or [`Partition`](crate::Partition) passes to one optimizer.
/// A selection preserves the traversal order of the original parameterized structure. When collecting a selection,
/// supply the entries in that order.
///
/// [`Parameterized`] exposes each selected path with its original segments so nested masks, decay rules and dimension
/// selectors can still match it. A selected root parameter contributes no suffix to a statistic path.
///
/// Equality and hashing use traversal order because [`Parameterized::parameters`] is positional. When collecting
/// `(ParameterPath, parameter)` pairs, duplicate paths keep their first position and take the last value. [`Masked`]
/// and [`Partition`](crate::Partition) reject duplicate selected paths.
#[derive(Clone, Debug)]
pub struct SelectedParameters<P>(IndexMap<ParameterPath, P>);

impl<P> SelectedParameters<P> {
    /// Creates an empty selection.
    #[inline]
    pub fn new() -> Self {
        Self(IndexMap::new())
    }

    /// Inserts one selected parameter, rejecting ambiguous paths before they overwrite a parameter.
    pub(super) fn insert_parameter(&mut self, path: ParameterPath, parameter: &P) -> Result<(), OptimizerError>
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

    /// Clones the selected parameters and rejects duplicate paths.
    fn select<S: Parameterized<P>>(structure: &S, mask: impl Fn(&ParameterPath) -> bool) -> Result<Self, OptimizerError>
    where
        P: Clone + Parameter,
    {
        let mut selected = Self::new();
        for (path, parameter) in structure.named_parameters() {
            if mask(&path) {
                selected.insert_parameter(path, parameter)?;
            }
        }
        Ok(selected)
    }
}

impl<P> Default for SelectedParameters<P> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<P: PartialEq> PartialEq for SelectedParameters<P> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.iter().eq(other.iter())
    }
}

impl<P: Eq> Eq for SelectedParameters<P> {}

impl<P: Hash> Hash for SelectedParameters<P> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.len().hash(state);
        for entry in self {
            entry.hash(state);
        }
    }
}

impl<P> Deref for SelectedParameters<P> {
    type Target = IndexMap<ParameterPath, P>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<P> DerefMut for SelectedParameters<P> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl<P> FromIterator<(ParameterPath, P)> for SelectedParameters<P> {
    #[inline]
    fn from_iter<I: IntoIterator<Item = (ParameterPath, P)>>(parameters: I) -> Self {
        Self(parameters.into_iter().collect())
    }
}

impl<P> IntoIterator for SelectedParameters<P> {
    type Item = (ParameterPath, P);
    type IntoIter = IntoIter<ParameterPath, P>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

impl<'o, P> IntoIterator for &'o SelectedParameters<P> {
    type Item = (&'o ParameterPath, &'o P);
    type IntoIter = Iter<'o, ParameterPath, P>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'o, P> IntoIterator for &'o mut SelectedParameters<P> {
    type Item = (&'o ParameterPath, &'o mut P);
    type IntoIter = IterMut<'o, ParameterPath, P>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

impl<P: Parameter> Parameterized<P> for SelectedParameters<P> {
    type Family = SelectedParameters<Placeholder>;

    type To<T: Parameter> = SelectedParameters<T>;

    type ParameterStructure = SelectedParameters<Placeholder>;

    type ParameterIterator<'t, T: 't + Parameter>
        = Values<'t, ParameterPath, T>
    where
        Self: 't;

    type ParameterIteratorMut<'t, T: 't + Parameter>
        = ValuesMut<'t, ParameterPath, T>
    where
        Self: 't;

    type ParameterIntoIterator<T: Parameter> = IntoValues<ParameterPath, T>;

    type NamedParameterIterator<'t, T: 't + Parameter>
        = Map<Iter<'t, ParameterPath, T>, fn((&'t ParameterPath, &'t T)) -> (ParameterPath, &'t T)>
    where
        Self: 't;

    type NamedParameterIteratorMut<'t, T: 't + Parameter>
        = Map<IterMut<'t, ParameterPath, T>, fn((&'t ParameterPath, &'t mut T)) -> (ParameterPath, &'t mut T)>
    where
        Self: 't;

    type NamedParameterIntoIterator<T: Parameter> = IntoIter<ParameterPath, T>;

    #[inline]
    fn parameter_count(&self) -> usize {
        self.len()
    }

    #[inline]
    fn parameter_structure(&self) -> Self::ParameterStructure {
        self.keys().map(|key| (key.clone(), Placeholder)).collect()
    }

    #[inline]
    fn parameters(&self) -> Self::ParameterIterator<'_, P> {
        self.values()
    }

    #[inline]
    fn parameters_mut(&mut self) -> Self::ParameterIteratorMut<'_, P> {
        self.values_mut()
    }

    #[inline]
    fn into_parameters(self) -> Self::ParameterIntoIterator<P> {
        self.0.into_values()
    }

    #[inline]
    fn named_parameters(&self) -> Self::NamedParameterIterator<'_, P> {
        self.iter().map(|(key, parameter)| (key.clone(), parameter))
    }

    #[inline]
    fn named_parameters_mut(&mut self) -> Self::NamedParameterIteratorMut<'_, P> {
        self.iter_mut().map(|(key, parameter)| (key.clone(), parameter))
    }

    #[inline]
    fn into_named_parameters(self) -> Self::NamedParameterIntoIterator<P> {
        self.0.into_iter()
    }

    fn paths(&self) -> Vec<ParameterPath> {
        // Emit each ancestor on its first visit so the leaf paths keep their map order.
        let mut paths = vec![ParameterPath::root()];
        let mut visited = HashSet::new();
        for key in self.keys() {
            let mut path = ParameterPath::root();
            for segment in key.segments() {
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

impl<P: Parameter> ParameterizedFamily<P> for SelectedParameters<Placeholder> {
    type To = SelectedParameters<P>;
}

/// State of the optimizer inside [`Masked`], initialized from the [`SelectedParameters`] map. The prefix
/// `$.inner_state` identifies the wrapped state. For example, with [`Momentum`](crate::Momentum),
/// `$.inner_state.accumulator.weights` holds the decaying sum for `$.weights`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct MaskedState<P: Parameter, S: Parameterized<P>> {
    /// State of the wrapped optimizer for the selected parameters.
    inner_state: S,

    /// Associates the state with its parameter type without storing it.
    parameter: PhantomData<fn() -> P>,
}

impl<P: Parameter, S: Parameterized<P>> MaskedState<P, S> {
    /// Returns the state of the wrapped optimizer for the selected parameters.
    #[inline]
    pub fn inner_state(&self) -> &S {
        &self.inner_state
    }
}

/// Applies `inner` only to parameters whose [`ParameterPath`] satisfies the mask. Other updates pass through unchanged.
/// To freeze a parameter, send its update to [`SetToZero`] with [`Self::freeze`].
///
/// The mask sees the paths from [`Parameterized::named_parameters`]. It must make the same choice for each path at
/// initialization and on every update. If two selected parameters share a path, [`OptimizerError::Parameter`] wraps
/// [`ParameterError::DuplicateParameterPaths`] because their statistics would share one key.
///
/// The inner optimizer receives [`SelectedParameters`] maps of parameters and updates. [`MaskedState`] stores
/// statistics only for the selected parameters. Every nested rule sees the original paths, including a root path. An
/// empty selection fails at initialization if the inner optimizer needs a parameter to create a step count. The inner
/// optimizer validates the shapes of selected arrays. Unselected updates pass through without shape checks until
/// [`apply_update`](crate::Optimizable::apply_update).
///
/// When [`UpdateContext`] includes the original gradients, the inner optimizer receives only the selected ones. Each
/// trial evaluates the objective on the full parameterized structure, varying only the selected parameters. If the
/// objective returns gradients, the inner optimizer again receives only the selected ones.
#[derive(Clone)]
pub struct Masked<O> {
    /// Optimizer for the selected parameters.
    inner: O,

    /// Chooses which parameter paths to pass to the inner optimizer.
    mask: Arc<dyn Fn(&ParameterPath) -> bool + Send + Sync>,
}

impl<O> Masked<O> {
    /// Creates a new [`Masked`] that applies `inner` to the parameters whose paths satisfy `mask`.
    #[inline]
    pub fn new<Mask: 'static + Fn(&ParameterPath) -> bool + Send + Sync>(inner: O, mask: Mask) -> Self {
        Self { inner, mask: Arc::new(mask) }
    }

    /// Returns the optimizer for the selected parameters.
    #[inline]
    pub fn inner(&self) -> &O {
        &self.inner
    }

    /// Returns whether the mask selects `path`.
    #[inline]
    pub fn selects(&self, path: &ParameterPath) -> bool {
        (self.mask)(path)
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
    fn fmt(&self, formatter: &mut Formatter<'_>) -> FormattingResult {
        // Masks are opaque functions, so they are not rendered.
        formatter.debug_struct("Masked").field("inner", &self.inner).finish_non_exhaustive()
    }
}

impl<P: Clone + Parameter, O: Optimizer<P>> Optimizer<P> for Masked<O> {
    type State<S: Parameterized<P>> = MaskedState<P, O::State<SelectedParameters<P>>>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let selected = SelectedParameters::select(parameters, |path| self.selects(path))?;
        Ok(MaskedState { inner_state: self.inner.initialize(&selected)?, parameter: PhantomData })
    }

    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        mut updates: S,
        state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let mut selection = Selection::new();
        Selection::route(from_mut(&mut selection), &mut updates, parameters, |path| {
            Ok(self.selects(path).then_some(0))
        })?;
        let inner_state = selection.transform(context, parameters, &self.inner, state.inner_state)?;
        Ok((updates, MaskedState { inner_state, parameter: PhantomData }))
    }
}

/// A [`Masked`] transformation that uses [`SetToZero`] to freeze the selected parameters. Use [`Masked::freeze`]
/// to supply the mask.
pub type Freeze = Masked<SetToZero>;

/// Inputs for one optimizer and the slots that receive its results.
pub(super) struct Selection<'o, P> {
    /// Parameters selected for this group.
    parameters: SelectedParameters<P>,

    /// Incoming updates at the selected paths.
    updates: SelectedParameters<P>,

    /// Mutable slots in the caller's update structure, in the original traversal order.
    destinations: Vec<(ParameterPath, &'o mut P)>,
}

impl<'o, P: Clone + Parameter> Selection<'o, P> {
    /// Creates an empty group before routing the parameters.
    pub(super) fn new() -> Self {
        Self { parameters: SelectedParameters::new(), updates: SelectedParameters::new(), destinations: Vec::new() }
    }

    /// Visits `updates` and `parameters` once. For each path, `group_index` returns an index into `selections` or
    /// `None` to pass the update through unchanged.
    pub(super) fn route<S: Parameterized<P>>(
        selections: &mut [Self],
        updates: &'o mut S,
        parameters: &S,
        group_index: impl Fn(&ParameterPath) -> Result<Option<usize>, OptimizerError>,
    ) -> Result<(), OptimizerError> {
        validate_parameter_count("parameters", updates.parameter_count(), parameters.parameter_count())?;
        let pairs = updates.named_parameters_mut().zip(parameters.named_parameters());
        for (index, ((path, update), (actual, parameter))) in pairs.enumerate() {
            validate_path("parameters", index, &path, &actual)?;
            if let Some(group) = group_index(&path)? {
                let selection = &mut selections[group];
                selection.parameters.insert_parameter(path.clone(), parameter)?;
                selection.updates.insert(actual, update.clone());
                selection.destinations.push((path, update));
            }
        }
        Ok(())
    }

    /// Transforms one group and writes the result back into the corresponding update slots.
    pub(super) fn transform<S: Parameterized<P>, O: Optimizer<P>>(
        self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        optimizer: &O,
        state: O::State<SelectedParameters<P>>,
    ) -> Result<O::State<SelectedParameters<P>>, OptimizerError> {
        let Selection { parameters: selected_parameters, updates: selected_updates, destinations } = self;

        // The objective needs all parameters. Rebuild each trial with the unselected parameters held fixed.
        let candidate = |selected: &SelectedParameters<P>| -> Result<S, OptimizerError> {
            let values = parameters.named_parameters().map(|(path, parameter)| {
                if selected_parameters.contains_key(&path) {
                    selected.get(&path).cloned().ok_or_else(|| OptimizerError::StructureMismatch {
                        message: format!("expected a selected parameter at `{path}`"),
                    })
                } else {
                    Ok(parameter.clone())
                }
            });
            Ok(S::from_parameters(parameters.parameter_structure(), values.collect::<Result<Vec<_>, _>>()?)?)
        };

        // Project the original gradients and the gradients of every trial onto the same paths.
        let select_gradients =
            |gradients: &S| SelectedParameters::select(gradients, |path| selected_parameters.contains_key(path));
        let selected_gradients = context.gradients().map(select_gradients).transpose()?;
        let selected_context = UpdateContext {
            value: context.value(),
            gradients: selected_gradients.as_ref(),
            value_function: context
                .value_function
                .as_ref()
                .map(|function| function.for_selection(parameters, &candidate)),
            value_and_gradient_function: context
                .value_and_gradient_function
                .as_ref()
                .map(|function| function.for_selection(parameters, &candidate, &select_gradients)),
        };

        let (mut selected_updates, state) =
            optimizer.transform(&selected_context, &selected_parameters, selected_updates, state)?;
        validate_parameter_count("updates", destinations.len(), selected_updates.len())?;

        for (path, destination) in destinations {
            *destination = selected_updates.swap_remove(&path).ok_or_else(|| OptimizerError::StructureMismatch {
                message: format!("expected an update for the selected parameter at `{path}`"),
            })?;
        }

        Ok(state)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use pretty_assertions::assert_eq;

    use ryft_core::{Add, Array, ArrayOperation, Mul, Reduce, ReductionKind, trace};

    use crate::combinators::chain::Chain;
    use crate::tests::{ArgumentProbe, RedactedKey, assert_parity, parity_updates, state_paths};
    use crate::{AdamW, Momentum, ScaleBySchedule, ScaleByZoomLineSearch, Sgd, UpdateArguments};

    use super::*;

    #[test]
    fn test_selected_parameters_new() {
        let mut selected = SelectedParameters::new();
        let root = ParameterPath::root();
        assert_eq!(selected.paths(), vec![root.clone()]);

        selected.insert(root.clone(), 7i32);
        assert_eq!(selected.paths(), vec![root.clone()]);
        assert_eq!(selected.parameter_paths().collect::<Vec<_>>(), vec![root]);
    }

    #[test]
    fn test_selected_parameters_from_iter() {
        let first = ParameterPath::root().index(0);
        let second = ParameterPath::root().index(1);
        let mut selected =
            SelectedParameters::from_iter([(second.clone(), 0), (first.clone(), 2), (second.clone(), 1)]);
        assert_eq!((&selected).into_iter().collect::<Vec<_>>(), vec![(&second, &1), (&first, &2)]);
        assert_ne!(selected, SelectedParameters::from_iter([(first.clone(), 2), (second.clone(), 1)]));

        for (_, parameter) in &mut selected {
            *parameter += 1;
        }
        assert_eq!(selected.into_iter().collect::<Vec<_>>(), vec![(second, 2), (first, 3)]);
    }

    #[test]
    fn test_selected_parameters_parameterized() {
        let mut selected = SelectedParameters::new();
        let layer = ParameterPath::root().field("layer");
        let layer_first = layer.clone().tuple_index(0);
        let layer_second = layer.clone().tuple_index(1);
        let other = ParameterPath::root().field("other");
        let other_first = other.clone().tuple_index(0);
        selected.insert(layer_first.clone(), 1i32);
        selected.insert(layer_second.clone(), 2i32);
        selected.insert(other_first.clone(), 3i32);

        // The traversal lists each ancestor before the first selected leaf that descends from it.
        assert_eq!(
            selected.paths(),
            vec![ParameterPath::root(), layer, layer_first.clone(), layer_second.clone(), other, other_first.clone()],
        );
        assert_eq!(
            selected.parameter_paths().collect::<Vec<_>>(),
            vec![layer_first.clone(), layer_second.clone(), other_first.clone()],
        );
        assert_eq!(selected.parameters().copied().collect::<Vec<_>>(), vec![1, 2, 3]);

        for (path, parameter) in selected.named_parameters_mut() {
            if path == layer_first {
                *parameter = 4;
            }
        }

        let structure = selected.parameter_structure();
        let named = selected.clone().into_named_parameters().collect::<Vec<_>>();
        assert_eq!(named, vec![(layer_first, 4), (layer_second, 2), (other_first, 3)]);
        assert_eq!(SelectedParameters::from_named_parameters(structure.clone(), named), Ok(selected));
        assert_eq!(
            SelectedParameters::from_parameters(structure, [1i32]),
            Err(ParameterError::MissingParameters { expected_count: 3, paths: None }),
        );
    }

    #[test]
    fn test_masked_new() {
        let masked = Masked::new(Momentum::new(0.5).unwrap(), |path| path == &ParameterPath::root().tuple_index(1));
        assert_eq!(masked.inner(), &Momentum::new(0.5).unwrap());
        assert!(masked.selects(&ParameterPath::root().tuple_index(1)));
        assert!(!masked.selects(&ParameterPath::root().tuple_index(0)));
    }

    #[test]
    fn test_masked_freeze() {
        // Frozen parameters receive zero updates. All other updates pass through unchanged.
        let freeze = Masked::freeze(|path| path == &ParameterPath::root().tuple_index(0));
        let parameters = (Array::scalar(1.0f32).unwrap(), Array::scalar(2.0f32).unwrap());
        let gradients = (Array::scalar(3.0f32).unwrap(), Array::scalar(4.0f32).unwrap());
        let state = freeze.initialize(&parameters).unwrap();
        assert_eq!(state.named_parameters().count(), 0);

        let (updates, _) = freeze.update(&parameters, gradients, state).unwrap();
        assert_eq!(updates, (Array::scalar(0f32).unwrap(), Array::scalar(4.0f32).unwrap()));
    }

    #[test]
    fn test_masked_freeze_reference_values() {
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
    fn test_masked_debug() {
        let masked = Masked::new(Momentum::new(0.5).unwrap(), |_| true);
        assert_eq!(
            format!("{masked:?}"),
            "Masked { inner: Momentum { decay: 0.5, nesterov: false, accumulator_data_type: None }, .. }",
        );
    }

    #[test]
    fn test_masked_initialize() {
        // The state of the wrapped optimizer holds statistics for the selected parameters only, named by their paths.
        let masked = Masked::new(Momentum::new(0.5).unwrap(), |path| path == &ParameterPath::root().key("weights"));
        assert_eq!(state_paths(&masked), vec!["$.inner_state.accumulator[\"weights\"]"]);

        let masked = Masked::new(Momentum::new(0.5).unwrap(), |_| true);
        let scalar = Array::scalar(0f32).unwrap();
        let parameters = ((scalar.clone(), scalar.clone()), scalar);
        let state = masked.initialize(&parameters).unwrap();
        assert_eq!(
            state.parameter_paths().map(|path| path.to_string()).collect::<Vec<_>>(),
            vec!["$.inner_state.accumulator.0.0", "$.inner_state.accumulator.0.1", "$.inner_state.accumulator.1"],
        );

        let masked = Masked::new(ScaleBySchedule::new(1.0f64), |_| false);
        assert!(matches!(
            masked.initialize(&vec![Array::scalar(1.0f32).unwrap()]),
            Err(OptimizerError::StructureMismatch { message })
                if message == "`ScaleBySchedule` requires at least one parameter to create its step count",
        ));
    }

    #[test]
    fn test_masked_initialize_duplicate_paths() {
        let masked = Masked::new(Momentum::new(0.5).unwrap(), |_| true);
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
        // Only `$.1` accumulates momentum. Gradients `2` and `1` give accumulator values `2` and `1 + 0.5 · 2 = 2`,
        // while the gradients of `$.0` pass through unchanged.
        let masked = Masked::new(Momentum::new(0.5).unwrap(), |path| path == &ParameterPath::root().tuple_index(1));
        let parameters = (Array::vector(vec![0.0f32, 0.0]).unwrap(), Array::scalar(0.0f32).unwrap());
        let state = masked.initialize(&parameters).unwrap();

        let gradients = (Array::vector(vec![1.0f32, -1.0]).unwrap(), Array::scalar(2.0f32).unwrap());
        let (updates, state) = masked.update(&parameters, gradients, state).unwrap();
        assert_eq!(updates, (Array::vector(vec![1.0f32, -1.0]).unwrap(), Array::scalar(2.0f32).unwrap()));
        assert_eq!(
            state.inner_state().accumulator().named_parameters().collect::<Vec<_>>(),
            vec![(ParameterPath::root().tuple_index(1), &Array::scalar(2.0f32).unwrap())],
        );

        let gradients = (Array::vector(vec![3.0f32, 4.0]).unwrap(), Array::scalar(1.0f32).unwrap());
        let (updates, _) = masked.update(&parameters, gradients, state).unwrap();
        assert_eq!(updates, (Array::vector(vec![3.0f32, 4.0]).unwrap(), Array::scalar(2.0f32).unwrap()));

        // The wrapped optimizer must reject state initialized for a different set of paths.
        let state = masked.initialize(&parameters).unwrap();
        let gradients = (Array::vector(vec![1.0f32, -1.0]).unwrap(), (Array::scalar(2.0f32).unwrap(),));
        let parameters = (Array::vector(vec![0.0f32, 0.0]).unwrap(), (Array::scalar(0.0f32).unwrap(),));
        assert!(matches!(
            masked.update(&parameters, gradients, state),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected the parameter count of `accumulator` to be 0 but got 1",
        ));
    }

    #[test]
    fn test_masked_update_mismatched_paths() {
        let masked = Masked::freeze(|_| true);
        let parameters = BTreeMap::from([("weights", Array::scalar(1f32).unwrap())]);
        let gradients = BTreeMap::from([("bias", Array::scalar(2f32).unwrap())]);
        let state = masked.initialize(&parameters).unwrap();

        assert!(matches!(
            masked.update(&parameters, gradients, state),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected path `$[\"bias\"]` at index 0 of `parameters` but got `$[\"weights\"]`",
        ));
    }

    #[test]
    fn test_masked_update_nested_decay() {
        // The outer mask selects every parameter. The inner mask excludes the bias, and AdamW decays only the weight.
        let optimizer = AdamW::new(1.0)
            .with_weight_decay(0.25)
            .unwrap()
            .with_weight_decay_mask(|path| path == &ParameterPath::root().tuple_index(0));
        let inner = Masked::new(optimizer, |path| path != &ParameterPath::root().tuple_index(1));
        let masked = Masked::new(inner, |_| true);
        let parameters = (Array::scalar(4f32).unwrap(), Array::scalar(2f32).unwrap());
        let gradients = (Array::scalar(0f32).unwrap(), Array::scalar(3f32).unwrap());
        let state = masked.initialize(&parameters).unwrap();

        let (updates, _) = masked.update(&parameters, gradients, state).unwrap();
        assert_eq!(updates, (Array::scalar(-1f32).unwrap(), Array::scalar(3f32).unwrap()));
    }

    #[test]
    fn test_masked_update_arguments() {
        // The probe sees only the original gradient 20 for `$.1`, but the objective still sees both parameters. The
        // probe returns `20 + 0.5 + (1 + 2) = 23.5` and the incoming update for `$.0` passes through.
        let masked = Masked::new(ArgumentProbe, |path| path == &ParameterPath::root().tuple_index(1));
        let parameters = (Array::scalar(1.0f32).unwrap(), Array::scalar(2.0f32).unwrap());
        let direction = (Array::scalar(5.0f32).unwrap(), Array::scalar(6.0f32).unwrap());
        let value = Array::scalar(0.5f32).unwrap();
        let gradients = (Array::scalar(10.0f32).unwrap(), Array::scalar(20.0f32).unwrap());
        let arguments = UpdateArguments::from_direction(direction.clone(), &value, &gradients)
            .unwrap()
            .with_value_function(&|parameters| Ok(Add::add(&parameters.0, &parameters.1)?));

        let state = masked.initialize(&parameters).unwrap();
        let (updates, _) = masked.update(&parameters, arguments, state).unwrap();
        assert_eq!(updates, (Array::scalar(5.0f32).unwrap(), Array::scalar(23.5f32).unwrap()));

        // Missing arguments stay missing for the wrapped optimizer.
        let state = masked.initialize(&parameters).unwrap();
        assert!(matches!(
            masked.update(&parameters, direction, state),
            Err(OptimizerError::MissingArgument { message })
                if message == "`ArgumentProbe` requires the `value` update argument, which was not provided",
        ));
    }

    #[test]
    fn test_masked_update_duplicate_argument_paths() {
        let masked = Masked::new(ArgumentProbe, |_| true);
        let parameters = BTreeMap::from([(RedactedKey::First, Array::scalar(1f32).unwrap())]);
        let state = masked.initialize(&parameters).unwrap();

        // Only the original gradients contain two keys that render as the same path.
        let mut gradients = parameters.clone();
        gradients.insert(RedactedKey::Second, Array::scalar(2f32).unwrap());
        let value = Array::scalar(0f32).unwrap();
        let arguments = UpdateArguments::from_direction(parameters.clone(), &value, &gradients).unwrap();
        assert_eq!(
            masked.update(&parameters, arguments, state),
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
            Masked::new(ScaleByZoomLineSearch::new(20).unwrap(), |path| path == &ParameterPath::root().tuple_index(1));
        let parameters = (Array::scalar(3.0f32).unwrap(), Array::vector(vec![1.0f32, 2.0]).unwrap());

        fn objective<P: Add + Mul + Reduce>((x, y): &(P, P)) -> Result<(P, (P, P)), OptimizerError> {
            let value = Add::add(&Mul::mul(x, x)?, &Mul::mul(y, y)?.reduce(&[0], ReductionKind::Sum)?)?;
            Ok((value, (Add::add(x, x)?, Add::add(y, y)?)))
        }

        let (value, gradients) = objective(&parameters).unwrap();
        let direction = (Array::scalar(7.0f32).unwrap(), Array::vector(vec![-2.0f32, -4.0]).unwrap());
        let arguments = UpdateArguments::from_direction(direction.clone(), &value, &gradients)
            .unwrap()
            .with_value_and_gradient_function(&objective);
        let state = masked.initialize(&parameters).unwrap();
        let (updates, result) = masked.update(&parameters, arguments, state.clone()).unwrap();
        assert_eq!(updates, (Array::scalar(7.0f32).unwrap(), Array::vector(vec![-1.0f32, -2.0]).unwrap()));
        assert_eq!(result.inner_state().step_size(), &Array::scalar(0.5f32).unwrap());

        // The staged search must carry the fixed scalar into the loop and project the trial gradients back out.
        let inputs = (parameters.clone(), direction, state);
        let (_, program) = trace(
            |(parameters, direction, state)| {
                let (value, gradients) = objective(&parameters)?;
                let arguments = UpdateArguments::from_direction(direction, &value, &gradients)?
                    .with_value_and_gradient_function(&objective);
                Ok(masked.update(&parameters, arguments, state)?)
            },
            inputs.clone(),
        )
        .unwrap();
        assert!(
            program
                .instructions()
                .iter()
                .any(|instruction| matches!(instruction.operation(), ArrayOperation::While(_)))
        );
        assert_eq!(program.interpret(inputs).unwrap(), (updates, result));
    }

    #[test]
    fn test_masked_update_reference_values() {
        // The mask selects only the weights, so the bias keeps its gradient as its update.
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
