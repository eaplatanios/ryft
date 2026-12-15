//! Einstein summation through [`Einsum`] and [`einsum`]. An einsum contracts any number of arrays according to
//! subscripts such as `"ij,jk->ik"`, which name every axis of every input and of the output. Labels that are absent
//! from the output are summed over, labels that are shared between inputs are aligned, and a label that is repeated
//! within one input selects its diagonal. Boolean inputs follow the logical reading of the same rules, in which sums
//! are disjunctions and products are conjunctions.
//!
//! Einsum is not a primitive operation. Like `jax.numpy.einsum`, it is decomposed into the pairwise [`Dot`]
//! contractions, [`Reduce`] sums, [`Diagonal`]s, and [`Transpose`]s of an [`EinsumPlan`], so every program transform
//! and backend supports it through those operations. The module has three layers:
//!
//!   - **Specification:** [`EinsumSpecification`] holds parsed subscripts, including ellipses and an implicit output.
//!   - **Plan:** [`EinsumSpecification::plan`] expands the subscripts for particular input types, selects the order
//!     of the contractions with an [`EinsumPathStrategy`], and returns the [`EinsumPlan`] that
//!     [`EinsumPlan::execute`] executes or stages. [`EinsumPlan::execute_with`] replaces the pairwise contraction
//!     (e.g., with a quantized dot operation).
//!   - **Frontends:** The [`Einsum`] value capability plans and contracts inline on every call, and the global
//!     [`einsum`] function creates an [`EinsumComposite`], which plans once for each input type signature and calls
//!     the contraction as one named composite.
//!
//! The path searches implement the strategies of [`opt_einsum`](https://github.com/dgasmith/opt_einsum), which
//! `jax.numpy.einsum` uses, with deterministic ordering by input identifier. Their paths may differ from JAX's,
//! because ties, heuristic pruning, and cached contraction assessments follow the Rust implementation's rules.
//!
//! # Example
//!
//! ```rust
//! # use ryft_core::{Array, Einsum, ProgramError};
//! # fn main() -> Result<(), ProgramError> {
//! let x = Array::matrix(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
//! let y = Array::matrix(3, 2, vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0])?;
//! assert_eq!(Array::einsum("ij,jk->ik", [&x, &y])?, Array::matrix(2, 2, vec![4.0, 5.0, 10.0, 11.0])?);
//! assert_eq!(x.einsum_with("ij,jk->", [&y])?, Array::scalar(30.0)?);
//! # Ok(())
//! # }
//! ```

use std::cell::{Cell, RefCell};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, VecDeque};
use std::fmt::Display;
use std::str::FromStr;
use std::sync::{Arc, Mutex};

use ryft_macros::capability;

use crate::arrays::{Array, ArrayIrType, ArrayType, DataType, Dimension, MeshAxisType, Sharding};
use crate::axes::MeshContext;
use crate::contexts::{Context, Domain, StagingContext};
use crate::operations::collectives::parallel_vary::{
    ManualVariationAlignment, ParallelVaryOperation, manual_variation_axes, vary_over_missing_manual_axes,
};
use crate::operations::comparisons::{Compare, CompareOperation, ComparisonDirection};
use crate::operations::composites::builders::{Composite, CompositeCallContext, composite};
use crate::operations::composites::configurations::JvpFromPrimal;
use crate::operations::composites::rules::definitions::{CompositeAttribute, CompositeKey};
use crate::operations::constants::iota_like::{IotaLike, IotaLikeOperation};
use crate::operations::constants::zero_like::{ZeroLike, ZeroLikeOperation};
use crate::operations::control_flow::select::{Select, SelectOperation};
use crate::operations::dot::{
    Dot, DotDimensionNumbers, DotOperation, DotPrecision, is_dot_accumulation_type, is_native_f8_dot_type,
};
use crate::operations::manipulation::conversions::{ConvertElementType, ConvertElementTypeOperation};
use crate::operations::manipulation::diagonal::Diagonal;
use crate::operations::manipulation::reshaping::Reshape;
use crate::operations::manipulation::transposition::Transpose;
use crate::operations::reductions::{Reduce, ReduceOperation, ReductionKind};
use crate::operations::sharding::axis_types::{auto_axes, auto_axes_input_shardings};
use crate::operations::sharding::reshard::{Reshard, ReshardOperation};
use crate::operations::{Capability, Random, RandomAlgorithm};
use crate::programs::{Operation, ProgramError, ProvenanceScope, TypeError, Typed, Value, ValueProjection};
use crate::tracing::{DomainTracer, DomainTracingContext};

/// Name that diagnostics and provenance scopes of this module use for an einsum operation.
const EINSUM_NAME: &str = "einsum";

/// One element of the subscript of an einsum input or output. A label is any character other than the ones that the
/// syntax of the subscripts uses (i.e., `,`, `-`, `>`, and `.`) and whitespace, so digits, punctuation, and symbols
/// are labels as well, like in `jax.numpy.einsum`. JAX only removes spaces from its subscripts, so it also reads other
/// whitespace (e.g., a tab) as a label, where the string form of an [`EinsumSpecification`] ignores all whitespace.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EinsumLabel {
    /// Label of one axis. Axes with the same label are aligned across inputs, and labels are ordered by their
    /// characters wherever an order is needed (e.g., for the axes of an implicit output).
    Named(char),

    /// Ellipsis (i.e., `...`), which stands for all axes of its input that no label names. The ellipses of all inputs
    /// are aligned at their last axes.
    Ellipsis,
}

impl EinsumLabel {
    /// Returns the label that the integer `index` of a label list denotes, or [`None`] if there are not that many
    /// labels. Indices map to `A` through `Z` and then `a` through `z`, like in the label lists of NumPy, and then to
    /// the alphabetic Unicode characters from `À` on in the order of their code points. Every returned label is valid
    /// in an [`EinsumSpecification`], and labels are ordered like their indices, so an implicit output orders its
    /// labels by their indices, like `numpy.einsum` does for integer labels. `jax.numpy.einsum` does the same for up to
    /// 26 distinct labels. With more, it orders the labels with the 27th to the 52nd smallest indices before the
    /// others, because [`opt_einsum`](https://dgasmith.github.io/opt_einsum/paths/introduction/) renames the labels
    /// by their rank to `a` through `z`, then `A` through `Z`, and then further Unicode characters before it orders
    /// them by those characters (e.g., 53 distinct labels are ordered as the ranks 26 to 51, 0 to 25, and then 52).
    pub fn from_index(index: usize) -> Option<Self> {
        const LETTERS: &[u8; 52] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
        let label = match LETTERS.get(index) {
            Some(letter) => Some(char::from(*letter)),
            None => ('À'..=char::MAX).filter(|label| label.is_alphabetic()).nth(index - LETTERS.len()),
        };
        label.map(Self::Named)
    }
}

impl Display for EinsumLabel {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Named(label) => write!(formatter, "{label}"),
            Self::Ellipsis => formatter.write_str("..."),
        }
    }
}

impl From<char> for EinsumLabel {
    #[inline]
    fn from(label: char) -> Self {
        Self::Named(label)
    }
}

/// Parsed subscripts of an einsum, which name the axes of every input and, optionally,
/// of the output. The [`FromStr`] implementation parses the string form of NumPy's
/// [`einsum`](https://numpy.org/doc/stable/reference/generated/numpy.einsum.html) (e.g., `"ij,jk->ik"`
/// or `"...ij,...jk"`), and [`Self::from_labels`] builds a specification from label lists:
///
///   - **Inputs:** Each input subscript has one label for every axis of its input. At most one ellipsis may stand for
///     the axes that no label names. A label that appears more than once in one input selects the diagonal along its
///     axes.
///   - **Output:** An explicit output lists every output axis once, in order, and every one of its labels must appear
///     in an input. Labels that it omits are summed over. Without an output (i.e., the implicit form), the output
///     consists of the axes of the ellipses followed by every label that appears exactly once across all inputs,
///     in the order of their characters.
///
/// A specification is independent of input types. [`Self::plan`] expands its ellipses and validates it against
/// particular inputs.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct EinsumSpecification {
    /// Parsed input [`EinsumLabel`]s.
    inputs: Vec<Vec<EinsumLabel>>,

    /// Parsed output [`EinsumLabel`], or [`None`] for the implicit form.
    output: Option<Vec<EinsumLabel>>,
}

impl EinsumSpecification {
    /// Creates a new [`EinsumSpecification`] from the label lists of its inputs and, optionally, of its output.
    ///
    /// # Errors
    ///
    /// Returns a [`TypeError`] if there is no input, a label is a character of the syntax of the subscripts (i.e.,
    /// `,`, `-`, `>`, or `.`) or whitespace, a subscript contains more than one ellipsis, the output repeats a label,
    /// or the output contains a label that no input contains.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use ryft_core::{EinsumLabel, EinsumSpecification};
    /// let labels = |indices: &[usize]| indices.iter().flat_map(|index| EinsumLabel::from_index(*index)).collect();
    /// let inputs = vec![labels(&[0, 1]), labels(&[1, 2])];
    /// assert_eq!(EinsumSpecification::from_labels(inputs, Some(labels(&[0, 2]))), "AB,BC->AC".parse());
    /// ```
    pub fn from_labels(inputs: Vec<Vec<EinsumLabel>>, output: Option<Vec<EinsumLabel>>) -> Result<Self, TypeError> {
        if inputs.is_empty() {
            return Err(TypeError::invalid(format!("`{EINSUM_NAME}` subscripts must have at least one input")));
        }

        for subscript in inputs.iter().chain(&output) {
            for label in subscript {
                if let EinsumLabel::Named(label) = label
                    && (matches!(label, ',' | '-' | '>' | '.') || label.is_whitespace())
                {
                    return Err(TypeError::invalid(format!(
                        "`{EINSUM_NAME}` subscripts contain the invalid label `{label}`",
                    )));
                }
            }

            if subscript.iter().filter(|label| **label == EinsumLabel::Ellipsis).count() > 1 {
                return Err(TypeError::invalid(format!(
                    "`{EINSUM_NAME}` subscripts contain more than one ellipsis in one subscript",
                )));
            }
        }

        if let Some(output) = &output {
            for (position, label) in output.iter().enumerate() {
                let EinsumLabel::Named(label) = label else { continue };
                if output[..position].contains(&EinsumLabel::Named(*label)) {
                    return Err(TypeError::invalid(format!(
                        "`{EINSUM_NAME}` output label `{label}` appears more than once",
                    )));
                }

                if !inputs.iter().any(|input| input.contains(&EinsumLabel::Named(*label))) {
                    return Err(TypeError::invalid(format!(
                        "`{EINSUM_NAME}` output label `{label}` does not appear in any input",
                    )));
                }
            }
        }

        Ok(Self { inputs, output })
    }

    /// Returns the [`EinsumLabel`] of each input of this [`EinsumSpecification`].
    #[inline]
    pub fn inputs(&self) -> &[Vec<EinsumLabel>] {
        &self.inputs
    }

    /// Returns the [`EinsumLabel`] of the output of this [`EinsumSpecification`], or [`None`] for the implicit form.
    #[inline]
    pub fn output(&self) -> Option<&[EinsumLabel]> {
        self.output.as_deref()
    }

    /// Plans this einsum for inputs of the provided types. This expands the ellipses for the ranks of the
    /// inputs, validates the subscripts against the input types, and selects the [`EinsumPathStep`]s with the
    /// [`EinsumPathStrategy`] of `options`. This is the analogue of `jax.numpy.einsum_path`, and the returned
    /// [`EinsumPlan`] can be executed or staged any number of times.
    ///
    /// Inputs of different element types are promoted to their common type, like the inputs of the elementwise
    /// operations and of `jax.numpy.einsum` are. That type is then the accumulation type of the einsum, unless
    /// `options` request one (refer to [`EinsumOptions::with_accumulation_type`] for the conversions). Element types
    /// that promote to no common type (e.g., the 8-bit floating-point types with any other type) need a requested
    /// accumulation type. Each label must have one extent across all inputs that contain it, except that inputs may
    /// have extent one where others have another extent (static or dynamic), in which case they are broadcast. The
    /// axes of a label that one input repeats must have equal extents. Extents are equal when they provably are
    /// (i.e., as computed by [`Dimension::has_equal_extents`]), and a dynamic extent is one when its bounds admit
    /// nothing else. A dynamic extent takes part in the path search as the largest extent that its bounds admit. JAX
    /// has no such bounds and uses extent `8`, which an extent without an upper bound uses here as well, unless its
    /// lower bound is larger.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if the number of inputs or their ranks do not match the subscripts, their element
    /// types differ, the extents of a label are inconsistent, or an explicit path is invalid for the inputs.
    pub fn plan(&self, input_types: &[ArrayType], options: &EinsumOptions) -> Result<EinsumPlan, ProgramError> {
        if input_types.len() != self.inputs.len() {
            return Err(TypeError::invalid(format!(
                "`{}` subscripts `{}` have {} inputs but got {}",
                EINSUM_NAME,
                self,
                self.inputs.len(),
                input_types.len(),
            ))
            .into());
        }

        if options.accumulation_type.is_none() {
            promoted_type(input_types)?;
        }

        let ranks = input_types.iter().map(ArrayType::rank).collect::<Vec<_>>();
        let (input_names, output_names) = self.expand(&ranks)?;

        // The path search uses the largest extent of every label. A dynamic extent counts as the largest extent that
        // its bounds admit, which is the cost that the selected path must be good for. Without an upper bound it
        // counts as extent 8, like every dynamic extent does in JAX, or as its lower bound when that is larger.
        let extents = label_extents(&input_names, input_types)?;
        let sizes = extents
            .iter()
            .map(|(name, extent)| {
                let bounds = extent.bounds();
                let size = bounds.upper().map_or(bounds.lower().max(8), |upper| upper.saturating_sub(1));
                (*name, size as u128)
            })
            .collect::<BTreeMap<_, _>>();

        // A single input is reduced on its own, and two inputs have only one contraction. More inputs are contracted
        // in the order that the strategy selects, where the positions of each step refer to the list of the remaining
        // inputs followed by the results of the earlier steps.
        let input_sets =
            input_names.iter().map(|names| names.iter().copied().collect()).collect::<Vec<BTreeSet<char>>>();
        let output_set = output_names.iter().copied().collect::<BTreeSet<char>>();
        let path = options.path_strategy().select_path(&input_sets, &output_set, &sizes)?;

        // Each step contracts one or two of the remaining inputs, removes the labels that neither the output nor any
        // other remaining input needs, and appends its result to the remaining inputs. The positions are taken from
        // the right, so the input at the larger position is the left-hand side of a pairwise step. An intermediate
        // result orders its labels by their first appearance in its two inputs, which minimizes transposes, and the
        // last step produces the output order. This is the contraction list of `opt_einsum.contract_path`.
        let mut remaining_sets = input_sets;
        let mut remaining_names = input_names.clone();
        let positions = path.iter().map(EinsumPathStep::positions).collect::<Vec<_>>();
        let step_count = positions.len();
        let mut steps = Vec::with_capacity(step_count);
        for (index, positions) in positions.into_iter().enumerate() {
            let step_sets = positions.iter().map(|position| remaining_sets.remove(*position)).collect::<Vec<_>>();
            let step_names = positions.iter().map(|position| remaining_names.remove(*position)).collect::<Vec<_>>();
            let contracted_set = step_sets.iter().flatten().copied().collect::<BTreeSet<char>>();
            let needed_set = remaining_sets.iter().flatten().chain(&output_set).copied().collect::<BTreeSet<char>>();
            let result_set = contracted_set.intersection(&needed_set).copied().collect::<BTreeSet<char>>();
            let result_names = if index + 1 == step_count {
                output_names.clone()
            } else {
                let appearance = step_names.iter().flatten().copied().collect::<Vec<_>>();
                let mut result_names = result_set.iter().copied().collect::<Vec<_>>();
                result_names.sort_by_key(|name| appearance.iter().position(|other| other == name));
                result_names
            };
            steps.push(EinsumStep {
                positions,
                contracted_names: contracted_set.difference(&result_set).copied().collect(),
                input_names: step_names,
                result_names: result_names.clone(),
            });
            remaining_sets.push(result_set);
            remaining_names.push(result_names);
        }

        Ok(EinsumPlan {
            specification: self.clone(),
            options: options.clone(),
            input_types: input_types.to_vec(),
            input_labels: input_names,
            output_labels: output_names,
            path,
            steps,
        })
    }

    /// Expands the ellipses of this specification for inputs of the provided ranks and resolves an implicit output,
    /// returning the labels of every input axis and of every output axis. The axes of the ellipses are named with the
    /// first symbols of [`einsum_symbol`] that the subscripts do not use, and the ellipses of all inputs are aligned
    /// at their last axes. This follows `opt_einsum.parser.parse_einsum_input`, so that the characters of the labels,
    /// which determine every order that an einsum derives from labels, are those that JAX uses.
    fn expand(&self, ranks: &[usize]) -> Result<(Vec<Vec<char>>, Vec<char>), TypeError> {
        let has_ellipsis =
            self.inputs.iter().chain(&self.output).flatten().any(|label| *label == EinsumLabel::Ellipsis);
        let used = self
            .inputs
            .iter()
            .chain(&self.output)
            .flatten()
            .filter_map(|label| match label {
                EinsumLabel::Named(label) => Some(*label),
                EinsumLabel::Ellipsis => None,
            })
            .collect::<BTreeSet<_>>();
        let ellipsis_count = if has_ellipsis { ranks.iter().copied().max().unwrap_or(0) } else { 0 };
        let ellipsis_names = (0..)
            .map_while(einsum_symbol)
            .filter(|symbol| !used.contains(symbol))
            .take(ellipsis_count)
            .collect::<Vec<_>>();
        if ellipsis_names.len() < ellipsis_count {
            return Err(TypeError::invalid(format!(
                "`{EINSUM_NAME}` subscripts `{self}` need {ellipsis_count} labels for the axes of their ellipses, \
                 which is more than there are",
            )));
        }

        let mut longest = 0;
        let mut input_names = Vec::with_capacity(self.inputs.len());
        for (index, (subscript, rank)) in self.inputs.iter().zip(ranks).enumerate() {
            let named_count = subscript.iter().filter(|label| **label != EinsumLabel::Ellipsis).count();
            let has_ellipsis = named_count != subscript.len();
            if (has_ellipsis && named_count > *rank) || (!has_ellipsis && named_count != *rank) {
                return Err(TypeError::invalid(format!(
                    "`{EINSUM_NAME}` subscript {index} of `{self}` does not match the rank {rank} of its input",
                )));
            }

            let ellipsis_count = rank - named_count;
            longest = longest.max(ellipsis_count);
            input_names.push(
                subscript
                    .iter()
                    .flat_map(|label| match label {
                        EinsumLabel::Named(label) => vec![*label],
                        EinsumLabel::Ellipsis => ellipsis_names[ellipsis_names.len() - ellipsis_count..].to_vec(),
                    })
                    .collect::<Vec<_>>(),
            );
        }

        let output_ellipsis_names = &ellipsis_names[ellipsis_names.len() - longest..];
        let output_names = match &self.output {
            Some(output) => output
                .iter()
                .flat_map(|label| match label {
                    EinsumLabel::Named(label) => vec![*label],
                    EinsumLabel::Ellipsis => output_ellipsis_names.to_vec(),
                })
                .collect::<Vec<_>>(),
            None => {
                // The implicit output has the axes of the ellipses first and then every other label that appears
                // exactly once across all inputs, in the order of their characters.
                let mut counts = BTreeMap::<char, usize>::new();
                for name in input_names.iter().flatten() {
                    *counts.entry(*name).or_default() += 1;
                }
                output_ellipsis_names
                    .iter()
                    .copied()
                    .chain(
                        counts
                            .into_iter()
                            .filter(|(name, count)| *count == 1 && !output_ellipsis_names.contains(name))
                            .map(|(name, _)| name),
                    )
                    .collect()
            }
        };

        Ok((input_names, output_names))
    }
}

impl Display for EinsumSpecification {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (index, input) in self.inputs.iter().enumerate() {
            if index > 0 {
                formatter.write_str(",")?;
            }
            for label in input {
                write!(formatter, "{label}")?;
            }
        }
        if let Some(output) = &self.output {
            formatter.write_str("->")?;
            for label in output {
                write!(formatter, "{label}")?;
            }
        }
        Ok(())
    }
}

impl FromStr for EinsumSpecification {
    type Err = TypeError;

    fn from_str(subscripts: &str) -> Result<Self, TypeError> {
        // Whitespace is insignificant, a single `->` separates the inputs from an explicit output, commas separate
        // the inputs, and three consecutive periods form an ellipsis.
        let subscripts = subscripts.chars().filter(|character| !character.is_whitespace()).collect::<String>();
        let parse = |subscript: &str| {
            let mut labels = Vec::new();
            let mut characters = subscript.chars().peekable();
            while let Some(character) = characters.next() {
                if character != '.' {
                    labels.push(EinsumLabel::Named(character));
                } else if characters.next() == Some('.') && characters.next() == Some('.') {
                    labels.push(EinsumLabel::Ellipsis);
                } else {
                    return Err(TypeError::invalid(format!(
                        "`{EINSUM_NAME}` subscripts contain an invalid ellipsis in `{subscript}`",
                    )));
                }
            }
            Ok(labels)
        };
        let (inputs, output) = match subscripts.split_once("->") {
            Some((inputs, output)) => (inputs, Some(output)),
            None => (subscripts.as_str(), None),
        };
        if inputs.contains(['-', '>']) || output.is_some_and(|output| output.contains(['-', '>', ','])) {
            return Err(TypeError::invalid(format!(
                "`{EINSUM_NAME}` subscripts must contain at most one `->`, after all of the inputs",
            )));
        }
        Self::from_labels(inputs.split(',').map(parse).collect::<Result<Vec<_>, _>>()?, output.map(parse).transpose()?)
    }
}

/// One step of the path of an einsum. Its positions refer to the list of the remaining inputs, which starts as the
/// inputs of the einsum. A step removes its inputs from that list and appends its result to it, so the last step
/// leaves the output of the einsum as the only remaining input.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum EinsumPathStep {
    /// Reduces the remaining input at the provided position on its own, which sums the labels that neither the output
    /// nor another remaining input contains and takes the diagonals of its repeated labels. This is a step with one
    /// position in the paths of `opt_einsum` (e.g., `(0,)`).
    Reduction(usize),

    /// Contracts the two remaining inputs at the provided positions.
    Contraction(usize, usize),
}

impl EinsumPathStep {
    /// Returns the positions of the inputs of this step with the larger one first, so that each position is valid
    /// after the inputs at the positions before it are removed.
    fn positions(&self) -> Vec<usize> {
        match *self {
            Self::Reduction(position) => vec![position],
            Self::Contraction(first, second) => vec![first.max(second), first.min(second)],
        }
    }
}

impl Display for EinsumPathStep {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Reduction(position) => write!(formatter, "({position},)"),
            Self::Contraction(first, second) => write!(formatter, "({first}, {second})"),
        }
    }
}

impl From<usize> for EinsumPathStep {
    #[inline]
    fn from(position: usize) -> Self {
        Self::Reduction(position)
    }
}

impl From<(usize, usize)> for EinsumPathStep {
    #[inline]
    fn from((first, second): (usize, usize)) -> Self {
        Self::Contraction(first, second)
    }
}

/// Strategy that selects the path of an einsum with more than two inputs (i.e., the order in which its inputs are
/// contracted). The path determines the sizes of the intermediate results and so the cost of the einsum. It does
/// not change the mathematical result, but it can change the computed one. Floating-point results are rounded in
/// another order, and with an accumulation type every intermediate result is converted to it, so a conversion that
/// discards information is applied to other partial results. For example, the `f32` scalars `1.9`, `1.9`, and `1.1`
/// at an `i32` accumulation type give 3 when the first two are contracted first and 2 when the last two are, and
/// complex inputs at a real accumulation type lose other imaginary contributions. JAX computes the same values
/// for the same paths. The searches are ports of the path optimizers of
/// [`opt_einsum`](https://dgasmith.github.io/opt_einsum/paths/introduction/) that `jax.numpy.einsum` accepts by name.
/// Every strategy is deterministic here. Input identifiers order tied candidates and disconnected components, so
/// paths can differ from other implementations of the same strategies.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum EinsumPathStrategy {
    /// Selects the search by the number of inputs, aiming to keep it fast. Up to 4 inputs use [`Self::Optimal`], up
    /// to 14 use [`Self::Branch`] (with all contractions up to six inputs, two up to eight, and one beyond), and more
    /// inputs use [`Self::Greedy`]. This is the default and the `"auto"` strategy that `jax.numpy.einsum` uses by
    /// default.
    #[default]
    Auto,

    /// Selects the search by the number of inputs like [`Self::Auto`], but spends more time for better paths.
    /// Up to 5 inputs use [`Self::Optimal`], up to 16 use [`Self::DynamicProgramming`], and more inputs use
    /// [`Self::RandomGreedy`] with 128 repetitions. This is the `"auto-hq"` strategy of `opt_einsum`.
    AutoHighQuality,

    /// Explores pairwise contraction orders exhaustively and keeps the first path with the fewest scalar operations.
    /// Cached assessments include the labels that the result must keep, including when several inputs have identical
    /// labels. Its cost grows factorially with the number of inputs.
    Optimal,

    /// Finds, for every group of inputs that summed labels connect, the pairwise contractions with the fewest scalar
    /// multiplications among the orders that take no outer product within the group, by combining the best contractions
    /// of ever larger subsets of its inputs. Its cost of a contraction is the number of combinations of the labels of
    /// its two inputs, which leaves out the additions of a contraction that sums a label. The other searches count
    /// those additions, so they can prefer another path within a group (e.g., for `ad,ade,abcde,ac->bc` with the
    /// extents `a = d = 2`, `b = c = 5`, and `e = 3`, this search selects a path of 712 multiplications and additions
    /// where another path without outer products takes 672). Labels that only one input contains are summed first with
    /// an [`EinsumPathStep::Reduction`]. The results of the groups are then combined one after the other from the
    /// smallest one up, which is a heuristic and can cost more than another order of combining them (e.g.,
    /// `ab,ab,cd,cd->abcd` with extents of 10 has four groups, and combining them in that order takes 20,100 scalar
    /// operations where multiplying each pair of equally labeled inputs first takes 10,200). Its cost grows
    /// exponentially with the number of connected inputs. This is the `"dp"` strategy of`opt_einsum`, which
    /// uses the same cost and combines the groups in the same way.
    DynamicProgramming,

    /// Explores the provided number of most promising contractions at every step, or all of them without a number, and
    /// abandons orders that fall far behind the best one found so far. These are the `"branch-all"`, `"branch-2"`, and
    /// `"branch-1"` strategies of `opt_einsum`.
    Branch(Option<usize>),

    /// Repeatedly contracts the pair of inputs that reduces the total size of the remaining inputs the most.
    Greedy,

    /// Runs [`Self::Greedy`] and then the provided number of repetitions less one of a randomized variant of it,
    /// which perturbs the costs of the candidate contractions and chooses among the best ones at random, and keeps
    /// the path with the fewest scalar operations. This is the `"random-greedy"` strategy of `opt_einsum` with 32
    /// repetitions and its `"random-greedy-128"` strategy with 128. Each randomized trial draws samples through
    /// [`Random`] using [`RandomAlgorithm::ThreeFry`], with its repetition number as the key and a zero counter.
    /// The paths are deterministic here, while the choices of `opt_einsum` differ between processes, so they are not
    /// the paths that JAX selects.
    RandomGreedy(usize),

    /// Repeatedly contracts the first two of the remaining inputs and appends their result to the remaining inputs,
    /// like `optimize=False` in JAX. Four inputs are therefore contracted as two pairs whose results are contracted
    /// last, and not from left to right.
    Unoptimized,

    /// Uses the provided [`EinsumPathStep`]s, which must leave one remaining input. This is the form of the paths
    /// that [`EinsumPlan::path`] returns and the analogue of an explicit `optimize` path of `jax.numpy.einsum`.
    /// Refer to [`Self::explicit`] for a convenient way to create it.
    Explicit(Vec<EinsumPathStep>),
}

impl EinsumPathStrategy {
    /// Creates an [`EinsumPathStrategy::Explicit`] strategy from the provided steps, each of which is a pair of
    /// positions for an [`EinsumPathStep::Contraction`] or one position for an [`EinsumPathStep::Reduction`]
    /// (e.g., `EinsumPathStrategy::explicit([(1, 2), (0, 1)])`).
    #[inline]
    pub fn explicit<S: Into<EinsumPathStep>, I: IntoIterator<Item = S>>(steps: I) -> Self {
        Self::Explicit(steps.into_iter().map(Into::into).collect())
    }

    /// Selects a deterministic path for the expanded input and output labels, validating an explicit path.
    fn select_path(
        &self,
        inputs: &[BTreeSet<char>],
        output: &BTreeSet<char>,
        sizes: &BTreeMap<char, u128>,
    ) -> Result<Vec<EinsumPathStep>, ProgramError> {
        let input_count = inputs.len();

        // Only inferred paths use these shortcuts. Explicit paths must still be validated for one or two inputs.
        if !matches!(self, Self::Explicit(_)) {
            match input_count {
                1 => return Ok(vec![EinsumPathStep::Reduction(0)]),
                2 => return Ok(vec![EinsumPathStep::Contraction(0, 1)]),
                _ => {}
            }
        }

        if matches!(self, Self::Branch(Some(0)) | Self::RandomGreedy(0)) {
            return Err(TypeError::invalid(format!(
                "`{}` path strategy `{:?}` requires a positive count",
                EINSUM_NAME, self,
            ))
            .into());
        }

        let pairwise = |path: Vec<(usize, usize)>| path.into_iter().map(EinsumPathStep::from).collect::<Vec<_>>();
        Ok(match self {
            Self::Auto => pairwise(Self::ssa_to_linear(&match input_count {
                ..=4 => Self::optimal_ssa_path(inputs, output, sizes),
                5..=6 => Self::branch_ssa_path(inputs, output, sizes, None),
                7..=8 => Self::branch_ssa_path(inputs, output, sizes, Some(2)),
                9..=14 => Self::branch_ssa_path(inputs, output, sizes, Some(1)),
                _ => Self::greedy_ssa_path(inputs, output, sizes)?,
            })),
            Self::AutoHighQuality => match input_count {
                ..=5 => pairwise(Self::ssa_to_linear(&Self::optimal_ssa_path(inputs, output, sizes))),
                6..=16 => Self::dynamic_programming_path(inputs, output, sizes)?,
                _ => pairwise(Self::ssa_to_linear(&Self::random_greedy_ssa_path(inputs, output, sizes, 128)?)),
            },
            Self::Optimal => pairwise(Self::ssa_to_linear(&Self::optimal_ssa_path(inputs, output, sizes))),
            Self::DynamicProgramming => Self::dynamic_programming_path(inputs, output, sizes)?,
            Self::Branch(branch_count) => {
                pairwise(Self::ssa_to_linear(&Self::branch_ssa_path(inputs, output, sizes, *branch_count)))
            }
            Self::Greedy => pairwise(Self::ssa_to_linear(&Self::greedy_ssa_path(inputs, output, sizes)?)),
            Self::RandomGreedy(repetitions) => {
                pairwise(Self::ssa_to_linear(&Self::random_greedy_ssa_path(inputs, output, sizes, *repetitions)?))
            }
            Self::Unoptimized => pairwise(vec![(0, 1); input_count - 1]),
            Self::Explicit(path) => {
                let mut remaining = input_count;
                for step in path {
                    let positions = step.positions();
                    if positions.iter().any(|position| *position >= remaining)
                        || matches!(step, EinsumPathStep::Contraction(first, second) if first == second)
                    {
                        return Err(TypeError::invalid(format!(
                            "`{EINSUM_NAME}` path step {step} must hold distinct positions among its {remaining} \
                             remaining inputs",
                        ))
                        .into());
                    }
                    remaining -= positions.len() - 1;
                }

                if path.is_empty() || remaining != 1 {
                    return Err(TypeError::invalid(format!(
                        "`{}` path must leave one remaining input but its {} steps leave {} of its {} inputs",
                        EINSUM_NAME,
                        path.len(),
                        remaining,
                        input_count,
                    ))
                    .into());
                }

                path.clone()
            }
        })
    }

    /// Returns the pairwise contractions with the fewest scalar operations that an exploration of every contraction
    /// order finds for the inputs and output of an einsum, in static single assignment form. Assessments depend
    /// on the labels that the output and the other remaining inputs need, as recorded by [`PathSearch`].
    fn optimal_ssa_path(
        inputs: &[BTreeSet<char>],
        output: &BTreeSet<char>,
        sizes: &BTreeMap<char, u128>,
    ) -> Vec<(usize, usize)> {
        let mut search = PathSearch::new(inputs, output, sizes);
        search.iterate_optimal(&(0..inputs.len()).collect(), 0);
        search.best_path
    }

    /// Returns a path for the `inputs` and `output` of an einsum that contracts every group of connected inputs with
    /// the fewest scalar multiplications among the orders that take no outer product within the group, and that
    /// combines the results of the groups heuristically. The cost of a contraction is the number of combinations of
    /// the labels of its two inputs, without the additions that the other searches count for a summed label. This is a
    /// port of the `DynamicProgramming` optimizer of `opt_einsum` with its default options and without a memory limit:
    ///
    ///   1. Labels that only one input contains are summed first. An input that keeps no label is finished by that,
    ///      and every other input takes part in the search with its remaining labels.
    ///   2. The remaining inputs are grouped by the summed labels that connect them. For each group, the best
    ///      contraction of every subset of its inputs is built from the best contractions of two smaller disjoint
    ///      subsets that share a summed label. The search only keeps contractions below a cost cap, which starts
    ///      at the size of the output labels of the group and grows until the whole group is contracted.
    ///   3. The results of the groups are combined one after the other from the smallest one up. This order is not
    ///      searched, so another one can take fewer scalar operations.
    ///
    /// Groups and their members are ordered by input identifier. The search always reaches a feasible cost cap,
    /// including for einsums with an empty input (e.g., `a,b,b->` with an empty first input).
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if a group of connected inputs has more inputs than the search supports.
    fn dynamic_programming_path(
        inputs: &[BTreeSet<char>],
        output: &BTreeSet<char>,
        sizes: &BTreeMap<char, u128>,
    ) -> Result<Vec<EinsumPathStep>, ProgramError> {
        let mut counts = BTreeMap::<char, usize>::new();
        for label in inputs.iter().flatten().chain(output) {
            *counts.entry(*label).or_default() += 1;
        }

        // Labels that only one input contains are summed first, and the inputs that keep a label take part
        // in the search.
        let mut searched_inputs = Vec::<BTreeSet<char>>::new();
        let mut nodes = Vec::<ContractionNode>::new();
        let mut searched_trees = Vec::<usize>::new();
        let mut trees = Vec::<usize>::new();
        for (position, input) in inputs.iter().enumerate() {
            let reduced = input.iter().filter(|label| counts[label] != 1).copied().collect::<BTreeSet<char>>();
            nodes.push(ContractionNode::Input(position));
            if reduced != *input {
                nodes.push(ContractionNode::Contraction(vec![nodes.len() - 1]));
            }
            let tree = nodes.len() - 1;
            if reduced.is_empty() && !input.is_empty() {
                trees.push(tree);
            } else {
                searched_inputs.push(reduced);
                searched_trees.push(tree);
            }
        }
        let mut tree_sizes = vec![1u128; trees.len()];

        // Inputs are connected when they share a summed label. Components and their members are ordered by input
        // identifier, which also orders equally large component results.
        let summed = searched_inputs
            .iter()
            .flatten()
            .filter(|label| !output.contains(label))
            .copied()
            .collect::<BTreeSet<char>>();
        let mut unused = (0..searched_inputs.len()).collect::<BTreeSet<_>>();
        let mut groups = Vec::new();
        while let Some(first) = unused.pop_first() {
            let mut group = BTreeSet::new();
            let mut pending = vec![first];
            while let Some(input) = pending.pop() {
                group.insert(input);
                let connected = unused
                    .iter()
                    .copied()
                    .filter(|other| {
                        searched_inputs[input]
                            .intersection(&searched_inputs[*other])
                            .any(|label| summed.contains(label))
                    })
                    .collect::<BTreeSet<_>>();
                pending.extend(connected.iter().copied());
                unused.retain(|input| !connected.contains(input));
            }
            groups.push(group.into_iter().collect::<Vec<_>>());
        }

        for group in groups {
            if group.len() > u128::BITS as usize {
                return Err(ProgramError::UnsupportedOperation {
                    message: format!(
                        "`{}` dynamic programming path search supports at most {} connected inputs but got {}",
                        EINSUM_NAME,
                        u128::BITS,
                        group.len(),
                    ),
                });
            }

            // Subsets are bitmaps over the group's sorted input identifiers.
            let members = group.clone();
            let subset_of = |input: &usize| 1u128 << members.partition_point(|member| member < input);
            let mut tables = (0..=group.len()).map(|_| ContractionTable::default()).collect::<Vec<_>>();
            for input in &group {
                tables[1].insert(subset_of(input), searched_inputs[*input].clone(), 0, searched_trees[*input]);
            }
            let group_labels =
                group.iter().flat_map(|input| &searched_inputs[*input]).copied().collect::<BTreeSet<char>>();
            let mut cost_cap =
                (&group_labels & output).iter().fold(1u128, |size, label| size.saturating_mul(sizes[label]));
            let cost_increment = group_labels.iter().map(|label| sizes[label]).min().map_or(2, |size| size.max(2));
            while tables[group.len()].entries.is_empty() {
                for subset_size in 2..=group.len() {
                    // The table of this size is taken out while the tables of the smaller sizes are read.
                    let mut table = std::mem::take(&mut tables[subset_size]);
                    for first_size in 1..=subset_size / 2 {
                        let second_size = subset_size - first_size;
                        for (first, first_labels, first_cost, first_tree) in &tables[first_size].entries {
                            for (second, second_labels, second_cost, second_tree) in &tables[second_size].entries {
                                // The two subsets are disjoint, and each pair of equally large ones is taken once.
                                if first & second != 0 || (first_size == second_size && first >= second) {
                                    continue;
                                }

                                // Outer products are skipped, so the two results share a label that is summed.
                                let shared = first_labels
                                    .intersection(second_labels)
                                    .filter(|label| !output.contains(label))
                                    .copied()
                                    .collect::<BTreeSet<char>>();
                                if shared.is_empty() {
                                    continue;
                                }
                                let either = first_labels | second_labels;
                                let cost = first_cost.saturating_add(*second_cost).saturating_add(
                                    either.iter().fold(1u128, |size, label| size.saturating_mul(sizes[label])),
                                );
                                let subset = first | second;
                                if cost > cost_cap || table.cost(subset).is_some_and(|best_cost| cost >= best_cost) {
                                    continue;
                                }

                                // The result keeps the labels that the output or an input outside of the subset needs.
                                let outside = members
                                    .iter()
                                    .enumerate()
                                    .filter(|(member, _)| subset >> member & 1 == 0)
                                    .flat_map(|(_, input)| &searched_inputs[*input])
                                    .copied()
                                    .collect::<BTreeSet<char>>();
                                let labels = either
                                    .iter()
                                    .filter(|label| !shared.contains(label) || outside.contains(label))
                                    .copied()
                                    .collect();
                                nodes.push(ContractionNode::Contraction(vec![*first_tree, *second_tree]));
                                table.insert(subset, labels, cost, nodes.len() - 1);
                            }
                        }
                    }
                    tables[subset_size] = table;
                }

                // A group always has a contraction without outer products, so the search ends once the cost cap reaches
                // its cost. The reference implementation gives up when the cap exceeds a naive bound on that cost
                // instead, which an unrelated empty input reduces to zero, so it fails for some valid einsums.
                if tables[group.len()].entries.is_empty() && cost_cap == u128::MAX {
                    return Err(ProgramError::UnsupportedOperation {
                        message: format!("`{EINSUM_NAME}` dynamic programming path search found no path"),
                    });
                }
                cost_cap = cost_cap.saturating_mul(cost_increment).max(1);
            }

            let (_, labels, _, tree) = &tables[group.len()].entries[0];
            tree_sizes.push(labels.iter().fold(1u128, |size, label| size.saturating_mul(sizes[label])));
            trees.push(*tree);
        }

        // The results are combined from the smallest one up, keeping the order of equally large ones.
        let mut order = (0..trees.len()).collect::<Vec<_>>();
        order.sort_by_key(|tree| tree_sizes[*tree]);
        let root = order
            .into_iter()
            .map(|tree| trees[tree])
            .reduce(|first, second| {
                nodes.push(ContractionNode::Contraction(vec![first, second]));
                nodes.len() - 1
            })
            .expect("an einsum should have at least one input");

        // The tree is unrolled from its root into the steps of a path, like `_tree_to_sequence` does. Each contraction
        // takes its inputs from the list of the remaining inputs, in which the results of the contractions that are
        // still pending follow the inputs of the einsum that were placed so far.
        let mut pending = vec![root];
        let mut placed = Vec::<usize>::new();
        let mut path = VecDeque::new();
        while let Some(ContractionNode::Contraction(children)) = pending.pop().map(|node| &nodes[node]) {
            let mut positions = Vec::new();
            let mut inputs = children
                .iter()
                .filter_map(|child| match nodes[*child] {
                    ContractionNode::Input(input) => Some(input),
                    ContractionNode::Contraction(_) => None,
                })
                .collect::<Vec<_>>();
            inputs.sort_unstable();

            for input in inputs {
                let position = placed.iter().filter(|other| **other < input).count();
                positions.push(position);
                placed.insert(position, input);
            }

            for child in children.iter().filter(|child| matches!(nodes[**child], ContractionNode::Contraction(_))) {
                positions.push(placed.len() + pending.len());
                pending.push(*child);
            }

            path.push_front(match positions.as_slice() {
                [position] => EinsumPathStep::Reduction(*position),
                [first, second] => EinsumPathStep::Contraction(*first, *second),
                _ => unreachable!("every contraction of the search has one or two children"),
            });
        }

        Ok(path.into())
    }

    /// Returns pairwise contractions for the `inputs` and `output` of an einsum, in static single assignment form, by
    /// exploring the `branch_count` most promising contractions at every step, or all of them without a `branch_count`.
    /// This is a port of `opt_einsum.paths.branch` with its default options and without a memory limit.
    fn branch_ssa_path(
        inputs: &[BTreeSet<char>],
        output: &BTreeSet<char>,
        sizes: &BTreeMap<char, u128>,
        branch_count: Option<usize>,
    ) -> Vec<(usize, usize)> {
        let mut search = PathSearch::new(inputs, output, sizes);
        search.iterate_branch(&(0..inputs.len()).collect(), 0, 0, branch_count);
        search.best_path
    }

    /// Returns pairwise contractions for the `inputs` and `output` of an einsum, in static single assignment form, by
    /// first multiplying inputs with equal labels, then repeatedly contracting the pair of inputs that frees the most
    /// memory, and finally taking outer products from the smallest results up. This is a port of
    /// `opt_einsum.paths.ssa_greedy_optimize` with its default options.
    fn greedy_ssa_path(
        inputs: &[BTreeSet<char>],
        output: &BTreeSet<char>,
        sizes: &BTreeMap<char, u128>,
    ) -> Result<Vec<(usize, usize)>, ProgramError> {
        Self::noisy_greedy_ssa_path(inputs, output, sizes, None)
    }

    /// Returns the pairwise contractions of [`Self::greedy_ssa_path`], optionally randomized with `noise`, like the
    /// trials of the `RandomGreedy` optimizer of `opt_einsum` are. With `noise`, every candidate cost is perturbed by
    /// a factor drawn from a normal distribution around one, every candidate is kept rather than the best one of each
    /// input, and each contraction is chosen among the eight best candidates with Boltzmann weights of their costs.
    /// Samples are drawn in batches through the eager [`Random`] capability of the generator state `noise`.
    fn noisy_greedy_ssa_path(
        inputs: &[BTreeSet<char>],
        output: &BTreeSet<char>,
        sizes: &BTreeMap<char, u128>,
        mut noise: Option<&mut Array>,
    ) -> Result<Vec<(usize, usize)>, ProgramError> {
        /// Candidate contraction of two remaining inputs, ordered by its cost and then by the identifiers
        /// of its inputs, which makes the order of the candidates total.
        type Candidate = (i128, usize, usize, BTreeSet<char>, BTreeSet<char>, BTreeSet<char>);

        // Each chosen candidate removes at least one input, so this batch covers every weighted choice in the trial.
        let mut selection_samples = match noise.as_deref_mut() {
            Some(state) => {
                let sample_type = ArrayType::new_static(DataType::F64, [inputs.len().saturating_sub(1)]);
                let (advanced_state, samples) = state.random_uniform(&sample_type)?;
                *state = advanced_state;
                samples.elements::<f64>()?.into_iter()
            }
            None => Vec::new().into_iter(),
        };

        // A label that every input contains can only be contracted in the last step, so it is treated like an output
        // label, which avoids comparing all pairs of the inputs that share it.
        let common = inputs.iter().skip(1).fold(inputs[0].clone(), |common, input| &common & input);
        let output = output | &common;

        // Inputs with equal labels are multiplied elementwise first.
        let mut next_identifier = inputs.len();
        let mut path = Vec::new();
        let mut remaining = BTreeMap::<BTreeSet<char>, usize>::new();
        for (identifier, input) in inputs.iter().enumerate() {
            if let Some(existing) = remaining.get_mut(input) {
                path.push((*existing, identifier));
                *existing = next_identifier;
                next_identifier += 1;
            } else {
                remaining.insert(input.clone(), identifier);
            }
        }

        // The inputs that contain each label that can be contracted, and the labels that at least two and
        // at least three inputs contain, which decide whether a contraction can remove a label.
        let mut label_inputs = BTreeMap::<char, BTreeSet<BTreeSet<char>>>::new();
        for input in remaining.keys() {
            for label in input.difference(&output) {
                label_inputs.entry(*label).or_default().insert(input.clone());
            }
        }
        let mut shared_by_two = label_inputs.iter().filter(|(_, inputs)| inputs.len() >= 2).map(|(label, _)| *label);
        let mut shared_by_two = shared_by_two.by_ref().collect::<BTreeSet<char>>();
        let mut shared_by_three = label_inputs
            .iter()
            .filter(|(_, inputs)| inputs.len() >= 3)
            .map(|(label, _)| *label)
            .collect::<BTreeSet<char>>();
        let mut footprints = remaining
            .keys()
            .map(|input| (input.clone(), input.iter().fold(1u128, |size, label| size.saturating_mul(sizes[label]))))
            .collect::<HashMap<_, _>>();

        // The candidates of an input are its contractions with `others`, ordered by the memory that they free,
        // where ties are broken by the identifiers of their inputs.
        let candidates = |first: &BTreeSet<char>,
                          others: &[BTreeSet<char>],
                          remaining: &BTreeMap<BTreeSet<char>, usize>,
                          footprints: &HashMap<BTreeSet<char>, u128>,
                          shared_by_two: &BTreeSet<char>,
                          shared_by_three: &BTreeSet<char>|
         -> Vec<Candidate> {
            others
                .iter()
                .map(|second| {
                    let either = first | second;
                    let both = first & second;
                    let result = either
                        .iter()
                        .filter(|label| {
                            output.contains(label)
                                || (both.contains(label) && shared_by_three.contains(label))
                                || (!both.contains(label) && shared_by_two.contains(label))
                        })
                        .copied()
                        .collect::<BTreeSet<char>>();
                    let cost =
                        i128::try_from(result.iter().fold(1u128, |size, label| size.saturating_mul(sizes[label])))
                            .unwrap_or(i128::MAX)
                            .saturating_sub(i128::try_from(footprints[first]).unwrap_or(i128::MAX))
                            .saturating_sub(i128::try_from(footprints[second]).unwrap_or(i128::MAX));
                    let (first, second) =
                        if remaining[first] > remaining[second] { (second, first) } else { (first, second) };
                    (cost, remaining[second], remaining[first], first.clone(), second.clone(), result)
                })
                .collect()
        };

        // Without noise only the best candidate of an input is kept. With noise all of them are, with perturbed costs.
        let mut normal_samples = Vec::new().into_iter();
        let mut push = |queue: &mut BinaryHeap<Reverse<Candidate>>,
                        candidates: Vec<Candidate>,
                        noise: &mut Option<&mut Array>|
         -> Result<(), ProgramError> {
            match noise {
                None => queue.extend(candidates.into_iter().min().map(Reverse)),
                Some(state) => {
                    for mut candidate in candidates {
                        if normal_samples.len() == 0 {
                            // Small batches amortize the array operations while bounding unused samples per trial.
                            let sample_type = ArrayType::new_static(DataType::F64, [64]);
                            let (advanced_state, samples) = state.random_normal(&sample_type)?;
                            **state = advanced_state;
                            normal_samples = samples.elements::<f64>()?.into_iter();
                        }
                        let factor = 1.0 + 0.01 * normal_samples.next().unwrap();
                        candidate.0 = (factor * candidate.0 as f64).round() as i128;
                        queue.push(Reverse(candidate));
                    }
                }
            }
            Ok(())
        };

        let mut queue = BinaryHeap::new();
        for inputs in label_inputs.values() {
            let mut inputs = inputs.iter().cloned().collect::<Vec<_>>();
            inputs.sort_by_key(|input| remaining[input]);
            for index in 0..inputs.len().saturating_sub(1) {
                let candidates = candidates(
                    &inputs[index],
                    &inputs[index + 1..],
                    &remaining,
                    &footprints,
                    &shared_by_two,
                    &shared_by_three,
                );
                push(&mut queue, candidates, &mut noise)?;
            }
        }

        loop {
            // A candidate is obsolete once one of its inputs was contracted. Without noise the best remaining candidate
            // is contracted. With noise one of the eight best ones is, where a candidate is the likelier the closer its
            // cost is to the best one, relative to the magnitude of that cost.
            let is_current =
                |candidate: &Candidate| remaining.contains_key(&candidate.3) && remaining.contains_key(&candidate.4);
            let (first, second, result) = match &mut noise {
                None => match queue.pop() {
                    Some(Reverse(candidate)) if is_current(&candidate) => (candidate.3, candidate.4, candidate.5),
                    Some(_) => continue,
                    None => break,
                },
                Some(_) => {
                    let mut choices = Vec::new();
                    while choices.len() < 8
                        && let Some(Reverse(candidate)) = queue.pop()
                    {
                        if is_current(&candidate) {
                            choices.push(candidate);
                        }
                    }
                    let Some(best) = choices.first() else { break };
                    let best_cost = best.0 as f64;
                    let temperature = best_cost.abs().max(1.0);
                    let weights = choices
                        .iter()
                        .map(|candidate| (-(candidate.0 as f64 - best_cost) / temperature).exp())
                        .collect::<Vec<_>>();
                    let target = selection_samples.next().unwrap() * weights.iter().sum::<f64>();
                    let mut cumulative = 0.0;
                    let choice = weights
                        .iter()
                        .position(|weight| {
                            cumulative += weight;
                            target < cumulative
                        })
                        .unwrap_or(weights.len() - 1);
                    let candidate = choices.remove(choice);
                    queue.extend(choices.into_iter().map(Reverse));
                    (candidate.3, candidate.4, candidate.5)
                }
            };

            let first_identifier = remaining.remove(&first).unwrap();
            let second_identifier = remaining.remove(&second).unwrap();
            for input in [&first, &second] {
                for label in input.difference(&output) {
                    label_inputs.get_mut(label).unwrap().remove(input);
                }
            }

            path.push((first_identifier, second_identifier));

            if let Some(existing) = remaining.get(&result) {
                path.push((*existing, next_identifier));
                next_identifier += 1;
            } else {
                for label in result.difference(&output) {
                    label_inputs.entry(*label).or_default().insert(result.clone());
                }
            }

            remaining.insert(result.clone(), next_identifier);
            next_identifier += 1;

            for label in first.iter().chain(second.difference(&output)) {
                let count = label_inputs.get(label).map_or(0, BTreeSet::len);
                if count >= 2 {
                    shared_by_two.insert(*label);
                } else {
                    shared_by_two.remove(label);
                }
                if count >= 3 {
                    shared_by_three.insert(*label);
                } else {
                    shared_by_three.remove(label);
                }
            }

            footprints
                .insert(result.clone(), result.iter().fold(1u128, |size, label| size.saturating_mul(sizes[label])));

            // The new result is a candidate with every remaining input that shares a label with it.
            let others = result
                .iter()
                .filter_map(|label| label_inputs.get(label))
                .flatten()
                .filter(|other| **other != result)
                .cloned()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect::<Vec<_>>();

            if !others.is_empty() {
                let candidates =
                    candidates(&result, &others, &remaining, &footprints, &shared_by_two, &shared_by_three);
                push(&mut queue, candidates, &mut noise)?;
            }
        }

        // The remaining results share no label that can be contracted, so their outer products are taken from the
        // smallest results up.
        let mut queue = remaining
            .iter()
            .map(|(input, identifier)| {
                Reverse((
                    (input & &output).iter().fold(1u128, |size, label| size.saturating_mul(sizes[label])),
                    *identifier,
                    input.clone(),
                ))
            })
            .collect::<BinaryHeap<_>>();
        let Reverse((_, mut first_identifier, mut first)) = queue.pop().unwrap();
        while let Some(Reverse((_, second_identifier, second))) = queue.pop() {
            path.push((first_identifier.min(second_identifier), first_identifier.max(second_identifier)));
            let result = &(&first | &second) & &output;
            queue.push(Reverse((
                result.iter().fold(1u128, |size, label| size.saturating_mul(sizes[label])),
                next_identifier,
                result,
            )));
            next_identifier += 1;
            Reverse((_, first_identifier, first)) = queue.pop().unwrap();
        }

        Ok(path)
    }

    /// Returns the pairwise contractions with the fewest scalar operations among those of [`Self::greedy_ssa_path`]
    /// and `repetitions - 1` variants of [`Self::noisy_greedy_ssa_path`], preferring a smaller largest intermediate
    /// among equally cheap paths. Each variant draws samples through [`Random`] from a [`RandomAlgorithm::ThreeFry`]
    /// state whose key is its repetition number and whose counter starts at zero, so the selected path is
    /// deterministic.
    fn random_greedy_ssa_path(
        inputs: &[BTreeSet<char>],
        output: &BTreeSet<char>,
        sizes: &BTreeMap<char, u128>,
        repetitions: usize,
    ) -> Result<Vec<(usize, usize)>, ProgramError> {
        let mut best = None::<((u128, u128), Vec<(usize, usize)>)>;
        for repetition in 0..repetitions {
            let mut noise = (repetition > 0)
                .then(|| Array::from_elements(RandomAlgorithm::ThreeFry.state_type(), &[repetition as u64, 0]))
                .transpose()?;
            let path = Self::noisy_greedy_ssa_path(inputs, output, sizes, noise.as_mut())?;

            // The cost of a path is its number of scalar operations and then the size of its largest result,
            // which are computed like `ssa_path_compute_cost` computes them.
            let mut labels = inputs.to_vec();
            let mut remaining = (0..inputs.len()).collect::<BTreeSet<_>>();
            let mut cost = (0u128, 0u128);
            for (first, second) in &path {
                remaining.remove(first);
                remaining.remove(second);
                let keep = remaining
                    .iter()
                    .flat_map(|input| &labels[*input])
                    .chain(output)
                    .copied()
                    .collect::<BTreeSet<char>>();
                let either = &labels[*first] | &labels[*second];
                let has_inner_product =
                    labels[*first].intersection(&labels[*second]).any(|label| !keep.contains(label));
                let result = &either & &keep;
                cost.0 = cost.0.saturating_add(
                    either
                        .iter()
                        .fold(1u128, |size, label| size.saturating_mul(sizes[label]))
                        .saturating_mul(if has_inner_product { 2 } else { 1 }),
                );
                cost.1 = cost.1.max(result.iter().fold(1u128, |size, label| size.saturating_mul(sizes[label])));
                remaining.insert(labels.len());
                labels.push(result);
            }

            if best.as_ref().is_none_or(|(best_cost, _)| cost < *best_cost) {
                best = Some((cost, path));
            }
        }

        Ok(best.map(|(_, path)| path).unwrap_or_default())
    }

    /// Converts pairwise contractions in static single assignment form, whose identifiers are never reused, into the
    /// positions that [`EinsumPathStrategy::Explicit`] uses, which refer to the list of the remaining inputs. This is a
    /// port of `opt_einsum.paths.ssa_to_linear`.
    fn ssa_to_linear(ssa_path: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut identifiers = (0..=ssa_path.len()).collect::<Vec<_>>();
        let mut path = Vec::with_capacity(ssa_path.len());
        for (next_identifier, (first, second)) in (ssa_path.len() + 1..).zip(ssa_path) {
            let first = identifiers.partition_point(|identifier| identifier < first);
            let second = identifiers.partition_point(|identifier| identifier < second);
            let (first, second) = (first.min(second), first.max(second));
            identifiers.remove(second);
            identifiers.remove(first);
            identifiers.push(next_identifier);
            path.push((first, second));
        }
        path
    }
}

// TODO(eaplatanios): Revisit the `reduction_order` option of `jax.numpy.einsum` once JAX releases and stabilizes
//  it. JAX added it on its `main` branch in November 2026, after version 0.12, and marks it as experimental (refer
//  to `jax/_src/reduction_order.py` there). It pins down the order in which floating-point values are accumulated
//  (e.g., strictly from left to right, or in tiles with an inner and an outer order), so that results are
//  reproducible bit for bit. The option belongs to the primitives and not to einsum, which only forwards it to a
//  single sum or contraction. Supporting it therefore means adding reduction orders to `ReduceOperation` and
//  `DotOperation` first, including a lowering that keeps backends from reordering the accumulation.
/// Options of an einsum, which select how its contractions are ordered and computed.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct EinsumOptions {
    /// Strategy that selects the order of the pairwise contractions.
    path_strategy: EinsumPathStrategy,

    /// Optional element type at which the einsum accumulates and which its output has.
    accumulation_type: Option<DataType>,

    /// Precision of every pairwise contraction.
    precision: DotPrecision,

    /// Optional requested [`Sharding`] of the output.
    output_sharding: Option<Sharding>,
}

impl EinsumOptions {
    /// Creates new [`EinsumOptions`] with the [`EinsumPathStrategy::Auto`] strategy, no accumulation type, the default
    /// precision, and no requested output sharding.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns these options with the provided [`EinsumPathStrategy`].
    #[inline]
    pub fn with_path_strategy(mut self, path_strategy: EinsumPathStrategy) -> Self {
        self.path_strategy = path_strategy;
        self
    }

    /// Returns these options with the provided accumulation type, which is the element type of the output. Without
    /// one, inputs of one element type are never converted, and inputs of different element types accumulate at the
    /// type that they promote to. Every pairwise contraction accumulates at it, and the output is converted to it last.
    /// Where a contraction or a sum cannot do that itself, element types are converted like JAX converts them:
    ///
    ///   - A sum converts its input first, unless the element type of the input is the type that the two promote to
    ///     (e.g., `bf16` inputs are summed at an `f16` accumulation type and `f32` inputs are summed at `f32`). The
    ///     8-bit floating-point types promote to no other type and are converted as well, where JAX fails.
    ///   - A `dot` accumulates floating-point inputs at every floating-point type and integers at wider integers of
    ///     the same signedness. Integer and Boolean inputs are converted first for every other numeric accumulation
    ///     type that is at least as wide (e.g., `u8` at `i32`, `i32` at `f32`, and Boolean inputs at `i32`, which
    ///     counts), and narrower types are rejected (e.g., `i32` at `i8`).
    ///   - Floating-point inputs are converted first for a complex accumulation type. For an integer or Boolean one
    ///     they are contracted at the type that the precision computes with (i.e., their own type, or the accumulation
    ///     type of an algorithm), and the result is converted (e.g., a product of `8.5` becomes `8` at `i32`).
    ///   - Complex inputs are converted first for a wider complex accumulation type. For a real or integer one that is
    ///     at least as wide as their components they are contracted at their own type, and the result is converted,
    ///     which discards its imaginary component.
    ///   - A result at the accumulation type that meets an input of another type converts that input first.
    ///
    /// An algorithm or a preset of the [`DotPrecision`] replaces the last four rules. It converts the inputs of
    /// a contraction to the types that it computes with and accumulates at its own type, so the inputs are not
    /// converted first and every accumulation type is supported (e.g., `i16` inputs are contracted at `f32` by the
    /// `F32_F32_F32` preset and the result is converted to an `f16` accumulation type). Two inputs of different element
    /// types are converted to the types that the algorithm computes with, after the algorithm is validated for the
    /// types that they have, so complex inputs are rejected like they are by a `dot`. Real and Boolean inputs support
    /// a complex accumulation type, which only the output is converted to.
    #[inline]
    pub fn with_accumulation_type<D: Into<Option<DataType>>>(mut self, accumulation_type: D) -> Self {
        self.accumulation_type = accumulation_type.into();
        self
    }

    /// Returns these options with the provided [`DotPrecision`], which every pairwise contraction uses.
    /// This is the `precision` argument of `jax.numpy.einsum`.
    #[inline]
    pub fn with_precision<P: Into<DotPrecision>>(mut self, precision: P) -> Self {
        self.precision = precision.into();
        self
    }

    /// Returns these options with a requested output [`Sharding`], which must cover every axis of the output, like
    /// every [`Sharding`] of a type. This is the `out_sharding` argument of `jax.numpy.einsum`, which additionally
    /// accepts a sharding of fewer axes. The request is realized like JAX realizes it:
    ///
    ///   - An einsum of one step gives the request to the last operation of that step, reordered to the
    ///     order of its axes when a transpose follows it. That operation is the pairwise contraction of an
    ///     [`EinsumPathStep::Contraction`] and the last sum of an [`EinsumPathStep::Reduction`], such as the sum of
    ///     an einsum of one input. After a step that ends with neither (e.g., the einsums `ij->ji`, `ij->ij`, and
    ///     `ii->i`), the output is resharded to the request with a [`Reshard`], where JAX accepts the request and
    ///     ignores it for the first two.
    ///   - An einsum of more than one step runs inside an [`auto_axes`] switch of the explicit axes of the mesh of
    ///     the request. The inputs lose their placement along those axes, the backend compiler places the results
    ///     of all steps, and the output is resharded to the request. Explicit placement of the earlier results
    ///     could be ambiguous or conflict with the request (e.g., a contraction of two inputs whose contracted
    ///     axes are sharded alike). A mesh without explicit axes has nothing to switch, so the request then goes
    ///     to the last operation as well.
    #[inline]
    pub fn with_output_sharding<S: Into<Option<Sharding>>>(mut self, output_sharding: S) -> Self {
        self.output_sharding = output_sharding.into();
        self
    }

    /// Returns the [`EinsumPathStrategy`] of these options.
    #[inline]
    pub fn path_strategy(&self) -> &EinsumPathStrategy {
        &self.path_strategy
    }

    /// Returns the optional accumulation type of these options.
    #[inline]
    pub fn accumulation_type(&self) -> Option<DataType> {
        self.accumulation_type
    }

    /// Returns the [`DotPrecision`] of these options.
    #[inline]
    pub fn precision(&self) -> DotPrecision {
        self.precision
    }

    /// Returns the requested output [`Sharding`] of these options, if any.
    #[inline]
    pub fn output_sharding(&self) -> Option<&Sharding> {
        self.output_sharding.as_ref()
    }
}

/// Plan of an einsum for inputs of particular types, which [`EinsumSpecification::plan`] creates. It holds the labels
/// of every input and output axis after expanding ellipses, the selected path, and the steps that realize it.
///
/// Every step consumes one or two of the remaining inputs and appends its result to them, following
/// `jax.numpy.einsum` step for step, so that equal paths stage the same contractions:
///
///   1. Axes of extent one whose label has another extent in the other input are squeezed away. A dynamic axis whose
///      bounds admit only extent one is summed away instead, because a reshape cannot remove it.
///   2. Labels that only one input contains once and that no later step needs are summed out of that input.
///   3. Labels that one input repeats are replaced by their [`Diagonal`], which reads only the elements of the
///      diagonal, where JAX masks the whole input and sums it. An input with a dynamic extent uses that masked sum
///      as well, because it supports diagonals that may be empty. A diagonal that no later step needs is summed.
///   4. The two inputs are contracted with one [`Dot`], whose batching dimensions are the shared labels that are still
///      needed and whose contracting dimensions are the shared labels that are not, in the order of their characters.
///      The contraction is first tried with its inputs exchanged, which more often produces the needed order of axes.
///   5. The result is transposed when its axes are still not in the needed order.
///
/// An [`EinsumPathStep::Reduction`] applies items 2, 3, and 5 to its one input. The sums of Boolean values are
/// disjunctions (i.e., [`ReductionKind::Any`]) and their contractions are disjunctions of conjunctions.
///
/// A plan can be reused for other inputs with the same ranks and consistent label extents, although its path was
/// selected for the extents of the types that it was created for.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct EinsumPlan {
    /// Specification that this plan was created from.
    specification: EinsumSpecification,

    /// Options that this plan was created with.
    options: EinsumOptions,

    /// Input types that this plan was created for.
    input_types: Vec<ArrayType>,

    /// Labels of the axes of every input, with ellipses expanded.
    input_labels: Vec<Vec<char>>,

    /// Labels of the axes of the output, with ellipses expanded.
    output_labels: Vec<char>,

    /// Selected steps. Refer to [`EinsumPathStep`] for their form.
    path: Vec<EinsumPathStep>,

    /// Steps that realize the path.
    steps: Vec<EinsumStep>,
}

impl EinsumPlan {
    /// Returns the [`EinsumSpecification`] that this plan was created from.
    #[inline]
    pub fn specification(&self) -> &EinsumSpecification {
        &self.specification
    }

    /// Returns the [`EinsumOptions`] that this plan was created with.
    #[inline]
    pub fn options(&self) -> &EinsumOptions {
        &self.options
    }

    /// Returns the labels of the axes of every input, with ellipses expanded.
    #[inline]
    pub fn input_labels(&self) -> &[Vec<char>] {
        &self.input_labels
    }

    /// Returns the labels of the axes of the output, with ellipses expanded and an implicit output resolved.
    #[inline]
    pub fn output_labels(&self) -> &[char] {
        &self.output_labels
    }

    /// Returns the selected steps, which are one [`EinsumPathStep::Reduction`] for an einsum of one input and
    /// [`EinsumPathStep::Contraction`]s for most strategies. [`EinsumPathStrategy::DynamicProgramming`] may also
    /// select reductions. The path can be passed to [`EinsumPathStrategy::Explicit`].
    #[inline]
    pub fn path(&self) -> &[EinsumPathStep] {
        &self.path
    }

    /// Returns the type of the output that [`Self::execute`] produces for inputs of the types that this plan was
    /// created for, by inferring the types of all of its steps without executing or staging them.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if a step is invalid for its input types (e.g., a pairwise contraction whose
    /// [`DotPrecision`] does not support them, or a requested output sharding that it rejects).
    #[inline]
    pub fn output_type(&self) -> Result<ArrayType, ProgramError> {
        Ok(self.infer()?.0)
    }

    /// Executes or stages this plan on `inputs` with [`Dot`] as the pairwise contraction, which uses the precision,
    /// accumulation type, and requested output sharding of the [`EinsumOptions`] of this plan. Concrete values compute
    /// the result and values that carry a context stage the steps of this plan inline.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if the number of inputs or their ranks do not match this plan, or if a step fails.
    pub fn execute<V>(&self, inputs: &[V]) -> Result<V, ProgramError>
    where
        V: Value<Type = ArrayType, Domain: MeshContext>
            + Compare
            + ConvertElementType
            + Diagonal
            + Dot
            + IotaLike
            + Reduce
            + Reshape
            + Reshard
            + Select
            + Transpose
            + ZeroLike,
    {
        let precision = self.options.precision;
        let steps = ValueSteps {
            contraction: RefCell::new(
                |lhs: &V,
                 rhs: &V,
                 dimensions: &DotDimensionNumbers,
                 accumulation_type: Option<DataType>,
                 output_sharding: Option<&Sharding>| {
                    lhs.dot_with_configuration(rhs, dimensions, precision, accumulation_type, output_sharding)
                },
            ),
        };

        let accumulation_type = self.options.accumulation_type;
        match self.automatic_axes() {
            Some((sharding, axes)) => Ok(auto_axes(
                |inputs: Vec<V>| self.run(&inputs, accumulation_type, true, precision, None, &steps),
                inputs.to_vec(),
                Some(&axes),
                sharding.clone(),
            )?),
            None => {
                let output_sharding = self.options.output_sharding.as_ref();
                self.run(inputs, accumulation_type, true, precision, output_sharding, &steps)
            }
        }
    }

    /// Executes or stages this plan on `inputs` like [`Self::execute`], but with `contraction` as the pairwise
    /// contraction. This is the analogue of the experimental `_dot_general` argument of `jax.numpy.einsum`, and it
    /// lets an einsum use another bilinear contraction (e.g., a quantized dot). The precision and the accumulation
    /// type of the [`EinsumOptions`] of this plan are not used, because `contraction` selects its own, and no
    /// element type is converted, so inputs of different element types reach `contraction` as they are.
    ///
    /// # Parameters
    ///
    ///   - `inputs`: Inputs of the einsum, in the order of its subscripts.
    ///   - `contraction`: Function that contracts its left-hand side and right-hand side inputs with the provided
    ///     [`DotDimensionNumbers`], whose result must have the axes of [`DotOperation`] in the same order. It also
    ///     receives the requested output [`Sharding`] when it computes the last contraction of a plan that gives the
    ///     request to its last operation. A plan of more than one step over a mesh with explicit axes runs inside
    ///     an [`auto_axes`] switch instead (refer to [`EinsumOptions::with_output_sharding`]), so `contraction`
    ///     then receives no sharding for any of its contractions, and the output is resharded to the request.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if the number of inputs or their ranks do not match this plan, or if a step fails.
    pub fn execute_with<V, F>(&self, inputs: &[V], mut contraction: F) -> Result<V, ProgramError>
    where
        V: Value<Type = ArrayType, Domain: MeshContext>
            + Compare
            + ConvertElementType
            + Diagonal
            + IotaLike
            + Reduce
            + Reshape
            + Reshard
            + Select
            + Transpose
            + ZeroLike,
        F: FnMut(&V, &V, &DotDimensionNumbers, Option<&Sharding>) -> Result<V, ProgramError>,
    {
        let steps = ValueSteps {
            contraction: RefCell::new(
                |lhs: &V,
                 rhs: &V,
                 dimensions: &DotDimensionNumbers,
                 _: Option<DataType>,
                 output_sharding: Option<&Sharding>| {
                    contraction(lhs, rhs, dimensions, output_sharding)
                },
            ),
        };

        let precision = DotPrecision::default();
        match self.automatic_axes() {
            Some((sharding, axes)) => Ok(auto_axes(
                |inputs: Vec<V>| self.run(&inputs, None, false, precision, None, &steps),
                inputs.to_vec(),
                Some(&axes),
                sharding.clone(),
            )?),
            None => self.run(inputs, None, false, precision, self.options.output_sharding.as_ref(), &steps),
        }
    }

    /// Infers the type of the output of [`Self::execute`] for the input types of this plan, together with the number
    /// of instructions that it stages, by running the steps of this plan over types.
    fn infer(&self) -> Result<(ArrayType, usize), ProgramError> {
        let steps = TypeSteps { precision: self.options.precision, instruction_count: Cell::new(0) };
        let options = &self.options;
        let output_type = match self.automatic_axes() {
            Some((sharding, axes)) => {
                // The switch reshards every sharded input, runs the steps, and reshards the output.
                let targets = auto_axes_input_shardings(&self.input_types, &axes, sharding)?;
                let inputs = self
                    .input_types
                    .iter()
                    .zip(&targets)
                    .map(|(input_type, target)| match target {
                        Some(target) => steps.reshard(input_type, target),
                        None => Ok(input_type.clone()),
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let output_type =
                    self.run(&inputs, options.accumulation_type, true, options.precision, None, &steps)?;
                steps.reshard(&output_type, sharding)?
            }
            None => {
                let output_sharding = options.output_sharding.as_ref();
                let inputs = &self.input_types;
                self.run(inputs, options.accumulation_type, true, options.precision, output_sharding, &steps)?
            }
        };
        Ok((output_type, steps.instruction_count.get()))
    }

    /// Returns the requested output sharding of this plan and the explicit axes of its mesh when this plan runs
    /// inside an [`auto_axes`] switch of those axes, and [`None`] when its last step receives the request instead
    /// (refer to [`EinsumOptions::with_output_sharding`]). Like in `jax.numpy.einsum`, the switch is used for a
    /// requested output sharding of a plan of more than one step.
    fn automatic_axes(&self) -> Option<(&Sharding, Vec<&str>)> {
        let sharding = self.options.output_sharding.as_ref().filter(|_| self.steps.len() > 1)?;
        let axes = sharding
            .mesh()
            .axes()
            .iter()
            .filter(|axis| axis.r#type() == MeshAxisType::Explicit)
            .map(|axis| axis.name())
            .collect::<Vec<_>>();
        (!axes.is_empty()).then_some((sharding, axes))
    }

    /// Runs the steps of this plan on `inputs` through `steps`, which either computes or stages every step on values
    /// or infers its type. This is a port of the `_einsum` function of JAX, except for repeated labels of inputs
    /// with static extents, whose diagonals are taken with [`Diagonal`].
    fn run<V: Clone + Typed<Type = ArrayType>, S: EinsumSteps<V>>(
        &self,
        inputs: &[V],
        accumulation_type: Option<DataType>,
        promotes_inputs: bool,
        precision: DotPrecision,
        output_sharding: Option<&Sharding>,
        steps: &S,
    ) -> Result<V, ProgramError> {
        if inputs.len() != self.input_labels.len() {
            return Err(TypeError::invalid(format!(
                "`{}` subscripts `{}` have {} inputs but got {}",
                EINSUM_NAME,
                self.specification,
                self.input_labels.len(),
                inputs.len(),
            ))
            .into());
        }

        let input_types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
        for (index, (input_type, names)) in input_types.iter().zip(&self.input_labels).enumerate() {
            let rank = input_type.rank();
            if rank != names.len() {
                return Err(TypeError::invalid(format!(
                    "`{}` subscript {} of `{}` does not match the rank {} of its input",
                    EINSUM_NAME, index, self.specification, rank,
                ))
                .into());
            }
        }

        // A plan that is reused for inputs of other types validates their label extents like a new plan would.
        if input_types != self.input_types {
            label_extents(&self.input_labels, &input_types)?;
        }

        // Inputs of different element types accumulate at the type that they promote to, unless an accumulation type
        // is requested. A custom contraction receives its inputs as they are.
        let accumulation_type = match accumulation_type {
            None if promotes_inputs => promoted_type(&input_types)?,
            accumulation_type => accumulation_type,
        };
        let state = EinsumExecution { steps, accumulation_type, precision };
        let mut values = inputs.to_vec();
        for (index, step) in self.steps.iter().enumerate() {
            let is_last = index + 1 == self.steps.len();
            let output_sharding = output_sharding.filter(|_| is_last);
            let mut reshard_sharding = None;
            let (value, names) = match step.positions.as_slice() {
                [position] => {
                    // Labels that appear once and are not in the output are summed with a single reduction, and
                    // repeated labels are replaced by their diagonal, which is summed when it is not in the output.
                    let value = values.remove(*position);
                    let names = step.input_names[0].clone();
                    let counts = count_names(&names);
                    let uniques = step
                        .contracted_names
                        .iter()
                        .copied()
                        .filter(|name| {
                            counts.iter().find(|(other, _)| other == name).map_or(0, |(_, count)| *count) == 1
                        })
                        .collect::<Vec<_>>();

                    // A requested output sharding goes to the sum that ends the step, which is the sum of the last
                    // repeated label or, without repeated labels, the sum of the labels that appear once. A step that
                    // ends with no sum (i.e., one that only keeps diagonals or reorders axes) has no operation that
                    // takes the request, so its result is resharded to it instead.
                    let last_repeated = counts.iter().filter(|(_, count)| *count > 1).map(|(name, _)| name).next_back();
                    let ends_with_sum = match last_repeated {
                        Some(name) => !step.result_names.contains(name),
                        None => !uniques.is_empty(),
                    };

                    if !ends_with_sum {
                        reshard_sharding = output_sharding;
                    }

                    let output = output_sharding
                        .filter(|_| ends_with_sum)
                        .map(|output_sharding| (output_sharding, step.result_names.as_slice()));
                    let uniques_output = output.filter(|_| last_repeated.is_none());
                    let (value, names) = state.sum_unique(value, names, uniques, uniques_output)?;
                    state.sum_repeats(value, names, &counts, &step.result_names, output)?
                }
                [lhs_position, rhs_position] => {
                    let lhs = values.remove(*lhs_position);
                    let rhs = values.remove(*rhs_position);
                    let lhs_names = step.input_names[0].clone();
                    let rhs_names = step.input_names[1].clone();

                    // An axis of extent one is squeezed away when the other input has another extent for its label,
                    // which broadcasts the squeezed input along that label.
                    let rhs_type = rhs.r#type().into_owned();
                    let (lhs, lhs_names) = state.filter_singleton_axes(lhs, lhs_names, &rhs_type, &rhs_names)?;
                    let lhs_type = lhs.r#type().into_owned();
                    let (rhs, rhs_names) = state.filter_singleton_axes(rhs, rhs_names, &lhs_type, &lhs_names)?;

                    // Labels that only one input contains, once, and that the result does not need are summed out of
                    // that input before the contraction.
                    let lhs_counts = count_names(&lhs_names);
                    let rhs_counts = count_names(&rhs_names);
                    let lhs_uniques = step
                        .contracted_names
                        .iter()
                        .copied()
                        .filter(|name| {
                            lhs_counts.iter().find(|(other, _)| other == name).map_or(0, |(_, count)| *count) == 1
                                && rhs_counts.iter().find(|(other, _)| other == name).map_or(0, |(_, count)| *count)
                                    == 0
                        })
                        .collect();
                    let (lhs, lhs_names) = state.sum_unique(lhs, lhs_names, lhs_uniques, None)?;
                    let rhs_uniques = step
                        .contracted_names
                        .iter()
                        .copied()
                        .filter(|name| {
                            rhs_counts.iter().find(|(other, _)| other == name).map_or(0, |(_, count)| *count) == 1
                                && lhs_counts.iter().find(|(other, _)| other == name).map_or(0, |(_, count)| *count)
                                    == 0
                        })
                        .collect();
                    let (rhs, rhs_names) = state.sum_unique(rhs, rhs_names, rhs_uniques, None)?;

                    // Labels that one input repeats are replaced by their diagonal, which is kept when the result
                    // or the other input contains the label and summed otherwise.
                    let keep_names = step.result_names.iter().chain(&rhs_names).copied().collect::<Vec<_>>();
                    let (lhs, lhs_names) = state.sum_repeats(lhs, lhs_names, &lhs_counts, &keep_names, None)?;
                    let keep_names = step.result_names.iter().chain(&lhs_names).copied().collect::<Vec<_>>();
                    let (rhs, rhs_names) = state.sum_repeats(rhs, rhs_names, &rhs_counts, &keep_names, None)?;

                    // The shared labels that the result needs are batching dimensions, in the order of the result,
                    // and the remaining shared labels are contracting dimensions, in the order of their characters.
                    let position = |names: &[char], name: &char| names.iter().position(|other| other == name).unwrap();
                    let contracted_names = step
                        .contracted_names
                        .iter()
                        .filter(|name| lhs_names.contains(name) || rhs_names.contains(name))
                        .collect::<Vec<_>>();
                    let batch_names = step
                        .result_names
                        .iter()
                        .filter(|name| lhs_names.contains(name) && rhs_names.contains(name))
                        .collect::<Vec<_>>();
                    let lhs_batch = batch_names.iter().map(|name| position(&lhs_names, name)).collect::<Vec<_>>();
                    let rhs_batch = batch_names.iter().map(|name| position(&rhs_names, name)).collect::<Vec<_>>();
                    let lhs_contracting =
                        contracted_names.iter().map(|name| position(&lhs_names, name)).collect::<Vec<_>>();
                    let rhs_contracting =
                        contracted_names.iter().map(|name| position(&rhs_names, name)).collect::<Vec<_>>();
                    let remaining = |names: &[char]| {
                        names
                            .iter()
                            .filter(|name| !batch_names.contains(name) && !contracted_names.contains(name))
                            .copied()
                            .collect::<Vec<_>>()
                    };
                    let remaining_lhs_names = remaining(&lhs_names);
                    let remaining_rhs_names = remaining(&rhs_names);
                    let batch_names = batch_names.into_iter().copied().collect::<Vec<_>>();

                    // Both orders of the two inputs are tried, in the hope that one of them needs no transpose.
                    // The path search tends to contract from right to left, so the exchanged order is tried first.
                    let exchanged_names = [batch_names.as_slice(), &remaining_rhs_names, &remaining_lhs_names].concat();
                    if exchanged_names == step.result_names {
                        let dimensions =
                            DotDimensionNumbers::new(rhs_contracting, lhs_contracting, rhs_batch, lhs_batch);
                        (state.contract(&rhs, &lhs, &dimensions, output_sharding)?, exchanged_names)
                    } else {
                        // A requested output sharding describes the axes of the output, so the contraction receives
                        // it in the order of its own axes when a transpose follows.
                        let names = [batch_names.as_slice(), &remaining_lhs_names, &remaining_rhs_names].concat();
                        let output_sharding = output_sharding
                            .map(|output_sharding| sharding_in_order(output_sharding, &names, &step.result_names))
                            .transpose()?;
                        let dimensions =
                            DotDimensionNumbers::new(lhs_contracting, rhs_contracting, lhs_batch, rhs_batch);
                        (state.contract(&lhs, &rhs, &dimensions, output_sharding.as_ref())?, names)
                    }
                }
                _ => unreachable!("every step of an einsum plan contracts one or two inputs"),
            };

            // The result has the labels of the step in some order, which a transpose turns into the needed one.
            let value = if names == step.result_names {
                value
            } else {
                let permutation = step
                    .result_names
                    .iter()
                    .map(|name| names.iter().position(|other| other == name).unwrap())
                    .collect::<Vec<_>>();
                state.steps.transpose(&value, permutation)?
            };
            let value = match reshard_sharding {
                Some(sharding) => state.steps.reshard(&value, sharding)?,
                None => value,
            };
            values.push(value);
        }

        let output = values.remove(0);
        match accumulation_type {
            Some(accumulation_type) => state.convert(output, accumulation_type),
            None => Ok(output),
        }
    }
}

/// Value-level Einstein summation capability, which contracts any number of values according to subscripts such
/// as `"ij,jk->ik"`. Every function plans the einsum for the types of its inputs and then executes or stages the
/// [`EinsumPlan`] inline, like `jax.numpy.einsum` does on every call. Refer to [`EinsumSpecification`] for the
/// subscripts, to [`EinsumSpecification::plan`] for the requirements on the inputs, and to [`EinsumPlan`] for the
/// decomposition. Use the global [`einsum`] function instead to plan once and call the contraction as one unit.
///
/// The universe parameter `T` defaults to the [`Capability`] universe of the implementor, so that homogeneous array
/// values implement this capability for [`ArrayType`] and array IR values implement it for [`ArrayIrType`]. Array IR
/// values contract through their array views, so their dynamic extents are supported, including along a label that
/// one input repeats.
///
/// # Example
///
/// ```rust
/// # use ryft_core::{Array, Einsum, ProgramError};
/// # fn main() -> Result<(), ProgramError> {
/// let matrix = Array::matrix(2, 2, vec![1.0, 2.0, 3.0, 4.0])?;
/// let vector = Array::vector(vec![10.0, 100.0])?;
/// assert_eq!(Array::einsum("ij,j->i", [&matrix, &vector])?, Array::vector(vec![210.0, 430.0])?);
/// assert_eq!(matrix.einsum_with("ii->i", [])?, Array::vector(vec![1.0, 4.0])?);
/// assert_eq!(matrix.einsum_with("ij,kj", [&matrix])?, Array::matrix(2, 2, vec![5.0, 11.0, 11.0, 25.0])?);
/// # Ok(())
/// # }
/// ```
#[capability]
pub trait Einsum<T = <Self as Capability>::Universe>: Capability + Sized {
    /// Contracts `inputs` according to `subscripts`, which are parsed into an [`EinsumSpecification`],
    /// with the default [`EinsumOptions`].
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if `subscripts` are invalid or do not match `inputs`, or if a step of the einsum
    /// cannot be executed or staged.
    #[inline]
    fn einsum<'i, I: IntoIterator<Item = &'i Self>>(subscripts: &str, inputs: I) -> Result<Self, ProgramError>
    where
        Self: 'i,
    {
        Self::einsum_with_options(&subscripts.parse()?, inputs, &EinsumOptions::default())
    }

    /// Contracts `self` followed by `others` according to `subscripts`, like [`Self::einsum`].
    #[inline]
    fn einsum_with<'i, I: IntoIterator<Item = &'i Self>>(
        &'i self,
        subscripts: &str,
        others: I,
    ) -> Result<Self, ProgramError> {
        Self::einsum(subscripts, std::iter::once(self).chain(others))
    }

    /// Contracts `inputs` according to `specification` with the provided [`EinsumOptions`], which select the order of
    /// the pairwise contractions, their precision, the accumulation type, and a requested output sharding. This is the
    /// most general function of this capability, and the other functions are implemented using it.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if `specification` does not match `inputs` (refer to
    /// [`EinsumSpecification::plan`]), or if a step of the einsum cannot be executed or staged.
    fn einsum_with_options<'i, I: IntoIterator<Item = &'i Self>>(
        specification: &EinsumSpecification,
        inputs: I,
        options: &EinsumOptions,
    ) -> Result<Self, ProgramError>
    where
        Self: 'i;
}

impl<V> Einsum<ArrayType> for V
where
    V: Value<Type = ArrayType, Domain: MeshContext>
        + Compare
        + ConvertElementType
        + Diagonal
        + Dot
        + IotaLike
        + Reduce
        + Reshape
        + Reshard
        + Select
        + Transpose
        + ZeroLike,
{
    fn einsum_with_options<'i, I: IntoIterator<Item = &'i Self>>(
        specification: &EinsumSpecification,
        inputs: I,
        options: &EinsumOptions,
    ) -> Result<Self, ProgramError>
    where
        Self: 'i,
    {
        let inputs = inputs.into_iter().cloned().collect::<Vec<_>>();
        let input_types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
        let plan = specification.plan(&input_types, options)?;
        // Attribute the staged decomposition to its einsum, like JAX's named call. The scope is purely diagnostic
        // and is a no-op under an eager context.
        let scope = ProvenanceScope::new(specification.to_string());
        let execute = || plan.execute(&inputs);
        match inputs.first() {
            Some(input) => input.domain().invoke_with_provenance_scope(scope, execute),
            None => execute(),
        }
    }
}

impl<V: Value<Type = ArrayIrType> + ValueProjection<ArrayType>> Einsum<ArrayIrType> for V
where
    V::Projected: Clone + Einsum<ArrayType>,
{
    fn einsum_with_options<'i, I: IntoIterator<Item = &'i Self>>(
        specification: &EinsumSpecification,
        inputs: I,
        options: &EinsumOptions,
    ) -> Result<Self, ProgramError>
    where
        Self: 'i,
    {
        // The einsum runs in the array universe over the array views of the inputs, which rejects first-class
        // dimension members.
        let inputs = inputs
            .into_iter()
            .map(|input| <V as ValueProjection<ArrayType>>::into_projected(input.clone()))
            .collect::<Result<Vec<_>, _>>()?;
        let output = <V::Projected as Einsum<ArrayType>>::einsum_with_options(specification, inputs.iter(), options)?;
        Ok(<V as ValueProjection<ArrayType>>::from_projected(output))
    }
}

/// Name of the [`CompositeKey`]s of the named composites that [`einsum`] creates.
pub const EINSUM_COMPOSITE_NAME: &str = "ryft.einsum";

/// Version of the [`CompositeKey`]s of the named composites that [`einsum`] creates. It changes whenever the
/// computation that a released key describes changes.
pub const EINSUM_COMPOSITE_VERSION: u32 = 1;

/// Einstein summation function created by [`einsum`] and [`einsum_with_options`], which calls the contraction as one
/// named composite. The function plans its einsum once for each input type signature and keeps the [`EinsumPlan`]s,
/// where the [`Einsum`] capability plans on every call, and each of its calls is one unit whose body is the
/// decomposition of the plan:
///
///   - A staged program holds one `composite` instruction for each call, and the calls with equal input types share
///     one body. A backend lowers the body, sharing one function between repeated calls.
///   - A backend that executes eagerly runs a whole call as one compiled unit, where the inline capability dispatches
///     every step of the decomposition separately.
///   - Differentiation and batching are derived from the body, so no rule is written by hand. Forward and reverse
///     mode differentiate the body in the caller, and batching batches the body structurally.
///
/// A plan that stages at most one instruction (e.g., a matrix product) gains nothing from the composite, so such calls
/// contract inline. Create the function once and reuse it, because a new function plans and traces its body again and
/// shares no compiled unit with another one. Use [`EinsumPlan::execute_with`] instead for a custom pairwise
/// contraction, which the key of a named composite cannot describe.
///
/// # Performance
///
/// The function pays off where dispatch dominates the contractions. The following table shows warm times for each call
/// using the eager XLA backend, measured on 2026-11-14 on one CPU device for `f32` matrices of extent 8 (in batches of
/// 4 for the `b` label), with the outputs of 20,000 calls awaited together:
///
///   | Subscripts        | Instructions | [`Einsum`] capability | [`EinsumComposite`] |
///   |-------------------|--------------|-----------------------|---------------------|
///   | `ij,jk->ik`       | 1            | 7.0 µs                | 5.7 µs              |
///   | `bij,bjk->ikb`    | 2            | 9.9 µs                | 6.0 µs              |
///   | `ij,jk,kl->il`    | 2            | 14.8 µs               | 6.3 µs              |
///   | `ij,jk,kl,lm->im` | 3            | 26.0 µs               | 6.9 µs              |
///
/// The capability parses and plans on every call and dispatches every instruction, where a call of the function is one
/// dispatch after a lookup of its plan. The two forms take the same time once the contractions dominate (at extent 256
/// in the same setup). Awaiting every output before the next call adds several microseconds to each call of either
/// form, and it made the capability the faster one for `bij,bjk->ikb` (12 µs against 17 µs), so measure when the
/// latency of single calls matters.
pub struct EinsumComposite<D: Domain<Type = ArrayType>>
where
    DomainTracingContext<D>: StagingContext<Type = ArrayType, Constant = D::Constant, Operation = D::Operation>,
{
    /// Plans of this einsum for the input type signatures that it was called with.
    plans: Arc<EinsumPlans>,

    /// Named composite whose body contracts its inputs with the plan for their types.
    composite: Composite<D::Constant, D::Operation, Vec<DomainTracer<D>>, DomainTracer<D>, JvpFromPrimal>,
}

impl<D: Domain<Type = ArrayType, Constant: 'static, Operation: 'static>> EinsumComposite<D>
where
    DomainTracingContext<D>: StagingContext<Type = ArrayType, Constant = D::Constant, Operation = D::Operation>,
{
    /// Returns the [`EinsumSpecification`] of this [`EinsumComposite`].
    #[inline]
    pub fn specification(&self) -> &EinsumSpecification {
        &self.plans.specification
    }

    /// Returns the [`EinsumOptions`] of this [`EinsumComposite`].
    #[inline]
    pub fn options(&self) -> &EinsumOptions {
        &self.plans.options
    }

    /// Contracts `inputs` according to the specification and the options of this [`EinsumComposite`]. Refer to
    /// [`EinsumSpecification::plan`] for the requirements on the inputs. Manual variation is aligned before the
    /// composite boundary, so its transpose sums the contributions of replicated inputs once.
    ///
    /// The domain of the inputs supplies the call context, so this function can be reused with eager and transformed
    /// values that share its constant and operation types.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if the specification does not match `inputs`, or if a step of the einsum cannot be
    /// executed or staged.
    pub fn call<V, C>(&self, inputs: Vec<V>) -> Result<V, ProgramError>
    where
        V: Value<Type = ArrayType, Domain = C>
            + ManualVariationAlignment
            + Compare
            + ConvertElementType
            + Diagonal
            + Dot
            + IotaLike
            + Reduce
            + Reshape
            + Reshard
            + Select
            + Transpose
            + ZeroLike,
        C: CompositeCallContext<Type = ArrayType, Value = V, Constant = D::Constant, Operation = D::Operation>,
    {
        let inputs = V::align_manual_variation(&inputs)?;
        let input_types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
        let planned = self.plans.planned(&input_types)?;
        if planned.instruction_count <= 1 {
            // One instruction is cheaper to stage or dispatch directly than through a composite boundary.
            let execute = || planned.plan.execute(&inputs);
            return match inputs.first() {
                Some(input) => input.domain().invoke_with_provenance_scope(planned.scope.clone(), execute),
                None => execute(),
            };
        }
        self.composite.call(inputs)
    }
}

/// Creates an Einstein summation function for `subscripts` with the default [`EinsumOptions`].
/// Refer to [`einsum_with_options`] for more information.
///
/// # Example
///
/// ```rust
/// # use ryft_core::{Array, ArrayOperation, EagerContext, Einsum, differentiate_at, einsum};
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let chain = einsum::<EagerContext<Array, ArrayOperation<Array>>>("ij,jk,kl->il")?;
/// let x = Array::matrix(1, 2, vec![1.0, 2.0])?;
/// let y = Array::matrix(2, 2, vec![1.0, 0.0, 0.0, 1.0])?;
/// let z = Array::matrix(2, 1, vec![3.0, 4.0])?;
/// assert_eq!(chain.call(vec![x.clone(), y.clone(), z.clone()])?, Array::matrix(1, 1, vec![11.0])?);
///
/// // The gradient with respect to the first input is derived from the decomposition.
/// let gradient = differentiate_at(x)
///     .with_captures((y, z))
///     .gradient(|x, (y, z)| chain.call(vec![x, y, z])?.einsum_with("ij->", []))?;
/// assert_eq!(gradient, Array::matrix(1, 2, vec![3.0, 4.0])?);
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns a [`ProgramError`] if `subscripts` cannot be parsed into an [`EinsumSpecification`].
#[inline]
pub fn einsum<D>(subscripts: &str) -> Result<EinsumComposite<D>, ProgramError>
where
    D: Domain<Type = ArrayType, Constant: 'static, Operation: 'static>,
    DomainTracer<D>: Compare
        + ConvertElementType
        + Diagonal
        + Dot
        + IotaLike
        + Reduce
        + Reshape
        + Reshard
        + Select
        + Transpose
        + ZeroLike,
    DomainTracingContext<D>: StagingContext<Type = ArrayType, Constant = D::Constant, Operation = D::Operation>,
{
    einsum_with_options(subscripts.parse()?, EinsumOptions::default())
}

/// Creates an Einstein summation function for `specification` with the provided [`EinsumOptions`], which calls the
/// contraction as one named composite. Refer to [`EinsumComposite`] for what the returned function does and for when
/// to prefer it over the [`Einsum`] capability, and to [`EinsumSpecification`] for the subscripts.
///
/// The [`CompositeKey`] of the composite has the name [`EINSUM_COMPOSITE_NAME`] and the version
/// [`EINSUM_COMPOSITE_VERSION`], and its attributes encode the subscripts, the path strategy, the accumulation
/// type, the precision, and a requested output sharding, so that equal keys describe equal computations.
///
/// # Errors
///
/// This function returns no error at present. It is fallible so that options that a named composite cannot describe
/// can be rejected when the function is created.
pub fn einsum_with_options<D>(
    specification: EinsumSpecification,
    options: EinsumOptions,
) -> Result<EinsumComposite<D>, ProgramError>
where
    D: Domain<Type = ArrayType, Constant: 'static, Operation: 'static>,
    DomainTracer<D>: Compare
        + ConvertElementType
        + Diagonal
        + Dot
        + IotaLike
        + Reduce
        + Reshape
        + Reshard
        + Select
        + Transpose
        + ZeroLike,
    DomainTracingContext<D>: StagingContext<Type = ArrayType, Constant = D::Constant, Operation = D::Operation>,
{
    // The attributes encode everything that determines the computation for given input types. Labels are encoded by
    // their code points and an ellipsis by `-1`, the path strategy by a fixed index followed by its parameters (i.e.,
    // a count, or the positions of every step of an explicit path), the precision by its kind followed by its fields,
    // and a requested output sharding by the code points of its rendering, which distinguishes different shardings.
    let integer = |value: usize| CompositeAttribute::Integer(value as i128);
    let subscript = |subscript: &[EinsumLabel]| {
        CompositeAttribute::Sequence(
            subscript
                .iter()
                .map(|label| match label {
                    EinsumLabel::Named(label) => CompositeAttribute::Integer(u32::from(*label) as i128),
                    EinsumLabel::Ellipsis => CompositeAttribute::Integer(-1),
                })
                .collect(),
        )
    };
    let path = match &options.path_strategy {
        EinsumPathStrategy::Auto => vec![integer(0)],
        EinsumPathStrategy::AutoHighQuality => vec![integer(5)],
        EinsumPathStrategy::Optimal => vec![integer(1)],
        EinsumPathStrategy::DynamicProgramming => vec![integer(6)],
        EinsumPathStrategy::Branch(branch_count) => vec![integer(7), CompositeAttribute::from(*branch_count)],
        EinsumPathStrategy::Greedy => vec![integer(2)],
        EinsumPathStrategy::RandomGreedy(repetitions) => vec![integer(8), integer(*repetitions)],
        EinsumPathStrategy::Unoptimized => vec![integer(3)],
        EinsumPathStrategy::Explicit(path) => std::iter::once(integer(4))
            .chain(path.iter().map(|step| match *step {
                EinsumPathStep::Reduction(position) => CompositeAttribute::Sequence(vec![integer(position)]),
                EinsumPathStep::Contraction(first, second) => {
                    CompositeAttribute::Sequence(vec![integer(first), integer(second)])
                }
            }))
            .collect(),
    };
    let output_sharding = options
        .output_sharding
        .as_ref()
        .map(|sharding| sharding.to_string().chars().map(|character| u32::from(character) as i128).collect::<Vec<_>>());
    let precision = match options.precision {
        DotPrecision::Inputs { lhs, rhs } => vec![integer(0), integer(lhs as usize), integer(rhs as usize)],
        DotPrecision::Algorithm(algorithm) => vec![
            integer(1),
            CompositeAttribute::DataType(algorithm.lhs_precision_type()),
            CompositeAttribute::DataType(algorithm.rhs_precision_type()),
            CompositeAttribute::DataType(algorithm.accumulation_type()),
            integer(algorithm.lhs_component_count()),
            integer(algorithm.rhs_component_count()),
            integer(algorithm.primitive_operation_count()),
            CompositeAttribute::Boolean(algorithm.allow_imprecise_accumulation()),
        ],
        DotPrecision::Preset(preset) => vec![integer(2), integer(preset as usize)],
    };
    let key = CompositeKey::new(EINSUM_COMPOSITE_NAME, EINSUM_COMPOSITE_VERSION)
        .with_attribute(
            "inputs",
            CompositeAttribute::Sequence(specification.inputs.iter().map(|input| subscript(input)).collect()),
        )
        .with_attribute(
            "output",
            CompositeAttribute::Optional(specification.output.as_deref().map(|output| Box::new(subscript(output)))),
        )
        .with_attribute("path", CompositeAttribute::Sequence(path))
        .with_attribute("accumulation_type", options.accumulation_type)
        .with_attribute("precision", CompositeAttribute::Sequence(precision))
        .with_attribute("output_sharding", output_sharding);
    let plans = Arc::new(EinsumPlans { specification, options, planned: Mutex::new(VecDeque::new()) });
    let body_plans = plans.clone();
    let rule_plans = plans.clone();
    let composite = composite(move |inputs: Vec<DomainTracer<D>>| {
        let input_types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
        body_plans.planned(&input_types)?.plan.execute(&inputs)
    })
    .with_named_composite(key, move |input_types: Vec<ArrayType>| {
        Ok(rule_plans.planned(&input_types)?.output_type.clone())
    })
    .with_jvp_from_primal();
    Ok(EinsumComposite { plans, composite })
}

/// Plans of one einsum for the input type signatures that an [`EinsumComposite`] was called with, which the output
/// type rule and the body of its composite and its calls share, so that each signature is planned once.
struct EinsumPlans {
    /// Specification of the einsum.
    specification: EinsumSpecification,

    /// Options of the einsum.
    options: EinsumOptions,

    /// Most recently planned input type signatures with their plans, oldest first.
    planned: Mutex<VecDeque<(Vec<ArrayType>, Arc<PlannedEinsum>)>>,
}

impl EinsumPlans {
    /// Number of input type signatures whose plans are kept, which matches the number of signatures for which a
    /// composite keeps its traced bodies.
    const CAPACITY: usize = 16;

    /// Returns the plan for inputs of the provided types, planning the einsum if it has no plan for them yet. The lock
    /// is not held while planning, whose path search can be expensive, so concurrent calls with new input types may
    /// each plan them, in which case the first plan is kept.
    fn planned(&self, input_types: &[ArrayType]) -> Result<Arc<PlannedEinsum>, ProgramError> {
        let find = |planned: &VecDeque<(Vec<ArrayType>, Arc<PlannedEinsum>)>| {
            planned.iter().find(|(planned_types, _)| planned_types == input_types).map(|(_, plan)| plan.clone())
        };
        if let Some(plan) = find(&self.planned.lock().expect("einsum plans should not be poisoned")) {
            return Ok(plan);
        }
        let plan = self.specification.plan(input_types, &self.options)?;
        let (output_type, instruction_count) = plan.infer()?;
        let scope = ProvenanceScope::new(self.specification.to_string());
        let plan = Arc::new(PlannedEinsum { plan, output_type, instruction_count, scope });
        let mut planned = self.planned.lock().expect("einsum plans should not be poisoned");
        if let Some(plan) = find(&planned) {
            return Ok(plan);
        }
        if planned.len() == Self::CAPACITY {
            planned.pop_front();
        }
        planned.push_back((input_types.to_vec(), plan.clone()));
        Ok(plan)
    }
}

/// [`EinsumPlan`] together with what [`EinsumPlan::infer`] computes for it.
struct PlannedEinsum {
    /// Plan of the einsum.
    plan: EinsumPlan,

    /// Type of the output of the plan.
    output_type: ArrayType,

    /// Number of instructions that the plan stages.
    instruction_count: usize,

    /// Provenance scope of the instructions that the plan stages inline, which is named after the specification.
    scope: ProvenanceScope,
}

/// One step of an [`EinsumPlan`], which contracts one or two of the remaining inputs.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct EinsumStep {
    /// Positions of the inputs of this step in the list of the remaining inputs. Each position is taken from the list
    /// after removing the inputs at the positions before it, and a pairwise step holds the larger position first.
    positions: Vec<usize>,

    /// Labels that this step removes, in the order of their characters.
    contracted_names: Vec<char>,

    /// Labels of the axes of every input of this step, in the order of [`Self::positions`].
    input_names: Vec<Vec<char>>,

    /// Labels of the axes of the result of this step.
    result_names: Vec<char>,
}

/// Execution policy for the primitive array steps of [`EinsumPlan::run`]. The shared decomposition owns label
/// bookkeeping, singleton broadcasting, repeated-label handling, element type conversions, and output ordering.
/// It runs with [`ValueSteps`] over array values to execute or stage those steps, or with [`TypeSteps`] over
/// [`ArrayType`] descriptors to infer their outputs and count their primitive instructions without tracing or
/// computing arrays. Sharing the decomposition keeps execution and inference on the same sequence of steps.
///
/// Every operation passes through this policy, including shape changes that are simple capability calls for
/// [`ValueSteps`], because [`TypeSteps`] must also count the instructions they would stage. [`EinsumComposite`]
/// uses that count to choose between an inline contraction and a named composite call. [`Self::contract`] also
/// supports the custom pairwise contraction of [`EinsumPlan::execute_with`]. The carrier's [`Typed`] bound supplies
/// its array metadata directly; the seven methods below are the operations that the policy interprets.
trait EinsumSteps<V: Typed<Type = ArrayType>> {
    /// Sums `value` along the provided axes, optionally requesting an output sharding. The sum of Boolean values is
    /// defined as their disjunction.
    fn reduce_sum(&self, value: &V, axes: &[usize], output_sharding: Option<&Sharding>) -> Result<V, ProgramError>;

    /// Contracts `lhs` and `rhs` with the provided dimension numbers, optionally accumulating at the provided type
    /// and requesting an output sharding.
    fn contract(
        &self,
        lhs: &V,
        rhs: &V,
        dimensions: &DotDimensionNumbers,
        accumulation_type: Option<DataType>,
        output_sharding: Option<&Sharding>,
    ) -> Result<V, ProgramError>;

    /// Transposes `value` with the provided permutation.
    fn transpose(&self, value: &V, permutation: Vec<usize>) -> Result<V, ProgramError>;

    /// Removes the provided axes of `value`, which have extent one.
    fn squeeze(&self, value: &V, axes: Vec<usize>) -> Result<V, ProgramError>;

    /// Returns the diagonal of `value` along `kept_axis` and `removed_axis`, in place of `kept_axis`.
    fn diagonal(&self, value: &V, kept_axis: usize, removed_axis: usize) -> Result<V, ProgramError>;

    /// Converts `value` to the provided element type.
    fn convert_element_type(&self, value: &V, data_type: DataType) -> Result<V, ProgramError>;

    /// Reshards `value` to the provided sharding.
    fn reshard(&self, value: &V, sharding: &Sharding) -> Result<V, ProgramError>;
}

/// [`EinsumSteps`] that compute or stage every step on values through their capabilities,
/// with `Contraction` as the pairwise contraction.
struct ValueSteps<Contraction> {
    /// Pairwise contraction, which may keep state of its own between its calls.
    contraction: RefCell<Contraction>,
}

impl<V, Contraction> EinsumSteps<V> for ValueSteps<Contraction>
where
    V: Value<Type = ArrayType>
        + Compare
        + ConvertElementType
        + Diagonal
        + IotaLike
        + Reduce
        + Reshape
        + Reshard
        + Select
        + Transpose
        + ZeroLike,
    Contraction: FnMut(&V, &V, &DotDimensionNumbers, Option<DataType>, Option<&Sharding>) -> Result<V, ProgramError>,
{
    #[inline]
    fn reduce_sum(&self, value: &V, axes: &[usize], output_sharding: Option<&Sharding>) -> Result<V, ProgramError> {
        value.reduce_with_output_sharding(
            axes,
            match value.r#type().data_type() {
                DataType::Boolean => ReductionKind::Any,
                _ => ReductionKind::Sum,
            },
            output_sharding.cloned(),
        )
    }

    #[inline]
    fn contract(
        &self,
        lhs: &V,
        rhs: &V,
        dimensions: &DotDimensionNumbers,
        accumulation_type: Option<DataType>,
        output_sharding: Option<&Sharding>,
    ) -> Result<V, ProgramError> {
        self.contraction.borrow_mut()(lhs, rhs, dimensions, accumulation_type, output_sharding)
    }

    #[inline]
    fn transpose(&self, value: &V, permutation: Vec<usize>) -> Result<V, ProgramError> {
        value.transpose(permutation)
    }

    #[inline]
    fn squeeze(&self, value: &V, axes: Vec<usize>) -> Result<V, ProgramError> {
        value.squeeze(axes)
    }

    #[inline]
    fn diagonal(&self, value: &V, kept_axis: usize, removed_axis: usize) -> Result<V, ProgramError> {
        // Static shapes read only the diagonal. Dynamic shapes use a masked sum, which also supports empty
        // diagonals and turns a negative zero on the diagonal into a positive one.
        if value.r#type().shape().dimensions().iter().all(|dimension| dimension.value().is_some()) {
            value.diagonal(0, kept_axis, removed_axis)
        } else {
            let kept_indices = value.iota_like(kept_axis, DataType::I64)?;
            let removed_indices = value.iota_like(removed_axis, DataType::I64)?;
            let diagonal = kept_indices.equal(&removed_indices)?.select(value, &value.zero_like()?)?;
            let kind = match value.r#type().data_type() {
                DataType::Boolean => ReductionKind::Any,
                _ => ReductionKind::Sum,
            };
            diagonal.reduce(&[removed_axis], kind)
        }
    }

    #[inline]
    fn convert_element_type(&self, value: &V, data_type: DataType) -> Result<V, ProgramError> {
        value.convert_element_type(data_type)
    }

    #[inline]
    fn reshard(&self, value: &V, sharding: &Sharding) -> Result<V, ProgramError> {
        value.reshard(sharding)
    }
}

/// [`EinsumSteps`] that infer the type of every step through the type inference of the operation that
/// [`ValueSteps`] stages for it, counting the instructions that the steps stage.
struct TypeSteps {
    /// Precision of every pairwise contraction.
    precision: DotPrecision,

    /// Number of instructions that the steps inferred so far stage.
    instruction_count: Cell<usize>,
}

impl TypeSteps {
    /// Records that the step that is being inferred stages `count` more instructions.
    #[inline]
    fn stage(&self, count: usize) {
        self.instruction_count.set(self.instruction_count.get() + count);
    }
}

impl EinsumSteps<ArrayType> for TypeSteps {
    fn reduce_sum(
        &self,
        value: &ArrayType,
        axes: &[usize],
        output_sharding: Option<&Sharding>,
    ) -> Result<ArrayType, ProgramError> {
        self.stage(1);
        let operation = ReduceOperation::new(
            axes.to_vec(),
            match value.data_type() {
                DataType::Boolean => ReductionKind::Any,
                _ => ReductionKind::Sum,
            },
        )
        .with_output_sharding(output_sharding.cloned())?;
        Ok(operation.infer_output_types(std::slice::from_ref(value), &[])?.remove(0))
    }

    fn contract(
        &self,
        lhs: &ArrayType,
        rhs: &ArrayType,
        dimensions: &DotDimensionNumbers,
        accumulation_type: Option<DataType>,
        output_sharding: Option<&Sharding>,
    ) -> Result<ArrayType, ProgramError> {
        // The `Dot` capability of staged values aligns the manual variation of its inputs before it stages their
        // contraction (refer to `ManualVariationAlignment`). Each input is placed on the mesh of a manual axis that
        // it lacks, if it has no sharding yet, and is then marked as varying over that axis.
        let types = [lhs.clone(), rhs.clone()];
        self.stage(1);
        let aligned = vary_over_missing_manual_axes(
            types.to_vec(),
            &types,
            &manual_variation_axes(&types),
            |mut input: ArrayType, axis, mesh| {
                if input.sharding().is_none() {
                    self.stage(1);
                    let rank = input.rank();
                    input = input
                        .with_sharding(Sharding::replicated(mesh.clone(), rank))
                        .map_err(|error| TypeError::invalid(error.to_string()))?;
                }
                self.stage(1);
                let operation = ParallelVaryOperation::new(axis.to_string());
                Ok(operation.infer_output_types(std::slice::from_ref(&input), &[])?.remove(0))
            },
        )?;
        let operation = DotOperation::new(dimensions.clone())
            .with_precision(self.precision)
            .with_accumulation_type(accumulation_type)
            .with_output_sharding(output_sharding.cloned());
        Ok(operation.infer_output_types(&aligned, &[])?.remove(0))
    }

    fn transpose(&self, value: &ArrayType, permutation: Vec<usize>) -> Result<ArrayType, ProgramError> {
        self.stage(1);
        value.transpose(permutation)
    }

    fn squeeze(&self, value: &ArrayType, axes: Vec<usize>) -> Result<ArrayType, ProgramError> {
        self.stage(1);
        value.squeeze(axes)
    }

    fn diagonal(&self, value: &ArrayType, kept_axis: usize, removed_axis: usize) -> Result<ArrayType, ProgramError> {
        // The main diagonal of two axes that share one extent is an iota and a gather for static extents, or a single
        // reshape when that extent is zero, because an empty diagonal reads nothing. Otherwise, a masked sum stages two
        // index arrays, their comparison, the zeros, the selection, and the sum.
        if value.shape().dimensions().iter().all(|dimension| dimension.value().is_some()) {
            self.stage(if value.dimension(kept_axis).value() == Some(0) { 1 } else { 2 });
            value.diagonal(0, kept_axis, removed_axis)
        } else {
            self.stage(6);
            let input = std::slice::from_ref(value);
            let indices = |axis: usize| -> Result<ArrayType, ProgramError> {
                let operation = IotaLikeOperation::<ArrayType>::new(axis, DataType::I64)?;
                Ok(operation.infer_output_types(input, &[])?.remove(0))
            };
            let mask = CompareOperation::<ArrayType>::new(ComparisonDirection::Equal)
                .infer_output_types(&[indices(kept_axis)?, indices(removed_axis)?], &[])?
                .remove(0);
            let zeros = ZeroLikeOperation::<ArrayType>::new().infer_output_types(input, &[])?.remove(0);
            let diagonal = SelectOperation::<ArrayType>::new()
                .infer_output_types(&[mask, value.clone(), zeros], &[])?
                .remove(0);
            let operation = ReduceOperation::new(
                vec![removed_axis],
                match value.data_type() {
                    DataType::Boolean => ReductionKind::Any,
                    _ => ReductionKind::Sum,
                },
            );
            Ok(operation.infer_output_types(&[diagonal], &[])?.remove(0))
        }
    }

    fn convert_element_type(&self, value: &ArrayType, data_type: DataType) -> Result<ArrayType, ProgramError> {
        self.stage(1);
        let operation = ConvertElementTypeOperation::<ArrayType>::new(data_type, false);
        Ok(operation.infer_output_types(std::slice::from_ref(value), &[])?.remove(0))
    }

    fn reshard(&self, value: &ArrayType, sharding: &Sharding) -> Result<ArrayType, ProgramError> {
        self.stage(1);
        let operation = ReshardOperation::new(sharding.clone());
        Ok(operation.infer_output_types(std::slice::from_ref(value), &[])?.remove(0))
    }
}

/// State of one run of [`EinsumPlan::run`], which holds the element type conversions that the steps share.
struct EinsumExecution<'s, S> {
    /// Primitive steps that the run computes, stages, or infers.
    steps: &'s S,

    /// Optional accumulation type that sums, mixed contractions, and the output are converted to.
    accumulation_type: Option<DataType>,

    /// Precision of every pairwise contraction, which decides the type that a contraction computes with.
    precision: DotPrecision,
}

impl<S> EinsumExecution<'_, S> {
    /// Converts `value` to `data_type`, unless it already has that element type.
    fn convert<V: Typed<Type = ArrayType>>(&self, value: V, data_type: DataType) -> Result<V, ProgramError>
    where
        S: EinsumSteps<V>,
    {
        if value.r#type().data_type() == data_type {
            Ok(value)
        } else {
            self.steps.convert_element_type(&value, data_type)
        }
    }

    /// Returns the intermediate element type that values of the element type `data_type` have at `accumulation_type`
    /// before the output is converted to it. That is the accumulation type itself, except that an algorithm never
    /// contracts complex values (refer to [`DotPrecision::validate`]). With an algorithm, real and Boolean values at
    /// a complex accumulation type are therefore kept at the type of its components, which represents them equally,
    /// where JAX makes them complex and discards their zero imaginary components again in the next contraction.
    fn accumulation_type(&self, data_type: DataType, accumulation_type: DataType) -> DataType {
        let is_algorithm = !matches!(self.precision, DotPrecision::Inputs { .. });
        match accumulation_type {
            DataType::C64 if is_algorithm && !data_type.is_complex() => DataType::F32,
            DataType::C128 if is_algorithm && !data_type.is_complex() => DataType::F64,
            accumulation_type => accumulation_type,
        }
    }

    /// Converts `value` to the accumulation type when one is requested, unless the element type of `value` is the type
    /// that the two promote to. This is the conversion that JAX applies before it sums, which sums at the element type
    /// of `value` only when the accumulation type adds nothing to it. Types without a common promotion (i.e., the 8-bit
    /// floating-point types with any other type) are converted as well. The value uses the intermediate element type
    /// returned by [`Self::accumulation_type()`].
    fn accumulated<V: Typed<Type = ArrayType>>(&self, value: V) -> Result<V, ProgramError>
    where
        S: EinsumSteps<V>,
    {
        let data_type = value.r#type().data_type();
        match self.accumulation_type {
            Some(accumulation_type)
                if data_type != accumulation_type
                    && DataType::promoted(&[data_type, accumulation_type]).ok() != Some(data_type) =>
            {
                let accumulation_type = self.accumulation_type(data_type, accumulation_type);
                self.convert(value, accumulation_type)
            }
            _ => Ok(value),
        }
    }

    /// Sums `value` along `axes` after converting it like [`Self::accumulated`] does.
    fn sum<V: Typed<Type = ArrayType>>(
        &self,
        value: V,
        axes: &[usize],
        output_sharding: Option<&Sharding>,
    ) -> Result<V, ProgramError>
    where
        S: EinsumSteps<V>,
    {
        let value = self.accumulated(value)?;
        self.steps.reduce_sum(&value, axes, output_sharding)
    }

    /// Sums the labels `uniques`, each of which names one axis of `value`, with a single reduction. With an `output`,
    /// which holds a requested output sharding and the labels of the axes that it describes, the reduction receives
    /// that sharding in the order of its own axes.
    fn sum_unique<V: Typed<Type = ArrayType>>(
        &self,
        value: V,
        mut names: Vec<char>,
        uniques: Vec<char>,
        output: Option<(&Sharding, &[char])>,
    ) -> Result<(V, Vec<char>), ProgramError>
    where
        S: EinsumSteps<V>,
    {
        if uniques.is_empty() {
            return Ok((value, names));
        }
        let axes = uniques
            .iter()
            .map(|unique| names.iter().position(|name| name == unique).unwrap())
            .collect::<Vec<_>>();
        names.retain(|name| !uniques.contains(name));
        let output_sharding = output
            .map(|(sharding, output_names)| sharding_in_order(sharding, &names, output_names))
            .transpose()?;
        let value = self.sum(value, &axes, output_sharding.as_ref())?;
        Ok((value, names))
    }

    /// Replaces every label that `counts` records as repeated in `value` by its diagonal, which takes the place of the
    /// last axis of the label, and sums the diagonals of the labels that `keep_names` does not contain. A diagonal that
    /// is kept is converted like the input of a sum. With an `output`, which holds a requested output sharding and the
    /// labels of the axes that it describes, the sum of the last repeated label receives that sharding in the order of
    /// its own axes.
    fn sum_repeats<V: Typed<Type = ArrayType>>(
        &self,
        mut value: V,
        mut names: Vec<char>,
        counts: &[(char, usize)],
        keep_names: &[char],
        output: Option<(&Sharding, &[char])>,
    ) -> Result<(V, Vec<char>), ProgramError>
    where
        S: EinsumSteps<V>,
    {
        let repeated = counts.iter().filter(|(_, count)| *count > 1).map(|(name, _)| name).collect::<Vec<_>>();
        for (index, repeated_name) in repeated.iter().enumerate() {
            // The diagonal of a value with a dynamic extent is a masked sum, which needs a zero of its element
            // type, so it is taken at a type that has one and converted back.
            let value_type = value.r#type().into_owned();
            let data_type = value_type.data_type();
            if !value_type.shape().dimensions().iter().all(|dimension| dimension.value().is_some()) {
                value = self.convert(
                    value,
                    match data_type {
                        DataType::F8E8M0FNU => DataType::F32,
                        data_type => data_type,
                    },
                )?;
            }

            loop {
                let axes = (0..names.len()).filter(|axis| names[*axis] == **repeated_name).collect::<Vec<_>>();
                let [removed_axis, .., kept_axis] = axes.as_slice() else { break };
                value = self.steps.diagonal(&value, *kept_axis, *removed_axis)?;
                names.remove(*removed_axis);
            }

            value = self.convert(value, data_type)?;
            if !keep_names.contains(repeated_name) {
                let axis = names.iter().position(|name| name == *repeated_name).unwrap();
                names.remove(axis);
                let output_sharding = output
                    .filter(|_| index + 1 == repeated.len())
                    .map(|(sharding, output_names)| sharding_in_order(sharding, &names, output_names))
                    .transpose()?;
                value = self.sum(value, &[axis], output_sharding.as_ref())?;
            } else {
                // JAX takes a kept diagonal with a sum over its masked input, which converts that input like every
                // other sum, so the diagonal is converted as well.
                value = self.accumulated(value)?;
            }
        }

        Ok((value, names))
    }

    /// Removes every axis of `value` that provably has extent one while the other input of its step has another extent
    /// for its label, which broadcasts `value` along that label. Static axes are squeezed away. A dynamic axis whose
    /// bounds admit only extent one cannot be removed by a reshape, so the axes are then summed away, which keeps their
    /// single elements. An element type without a zero is converted to `f32` for the sum and converted back afterwards.
    fn filter_singleton_axes<V: Typed<Type = ArrayType>>(
        &self,
        value: V,
        mut names: Vec<char>,
        other_type: &ArrayType,
        other_names: &[char],
    ) -> Result<(V, Vec<char>), ProgramError>
    where
        S: EinsumSteps<V>,
    {
        let value_type = value.r#type().into_owned();
        let squeezed_axes = (0..names.len())
            .filter(|axis| {
                value_type.dimension(*axis).bounds().extent() == Some(1)
                    && other_names
                        .iter()
                        .position(|name| *name == names[*axis])
                        .is_some_and(|other_axis| other_type.dimension(other_axis).bounds().extent() != Some(1))
            })
            .collect::<Vec<_>>();

        if squeezed_axes.is_empty() {
            return Ok((value, names));
        }

        let value = if squeezed_axes.iter().all(|axis| value_type.dimension(*axis) == Dimension::Static(1)) {
            self.steps.squeeze(&value, squeezed_axes.clone())?
        } else {
            // The sum needs a zero of the element type, so it is taken at a type that has one and converted back.
            let data_type = value_type.data_type();
            let value = self.convert(
                value,
                match data_type {
                    DataType::F8E8M0FNU => DataType::F32,
                    data_type => data_type,
                },
            )?;
            let value = self.steps.reduce_sum(&value, &squeezed_axes, None)?;
            self.convert(value, data_type)?
        };

        for axis in squeezed_axes.into_iter().rev() {
            names.remove(axis);
        }

        Ok((value, names))
    }

    /// Contracts `lhs` and `rhs` at the accumulation type when one is requested, converting element types where a
    /// `dot` cannot accumulate its inputs at that type itself. A `dot` accumulates two inputs of one element type as
    /// [`is_dot_accumulation_type`] describes, and two distinct 8-bit floating-point types natively. The remaining
    /// cases follow what JAX computes for them:
    ///
    ///   - Inputs of different element types are both converted to the accumulation type first, which happens when
    ///     an earlier result at the accumulation type meets an input.
    ///   - Floating-point inputs are converted first for a complex accumulation type. For every other kind of
    ///     accumulation type they are contracted at their own type, and the result is converted, so a fractional
    ///     product is truncated once.
    ///   - Complex inputs are converted first for a wider complex accumulation type. For a real or integer accumulation
    ///     type that is at least as wide as their components, they are contracted at their own type and the result is
    ///     converted, which discards its imaginary component.
    ///   - Integer and Boolean inputs are converted first when the accumulation type is numeric and at least as wide.
    ///   - Every other combination is left for the `dot` to reject.
    ///
    /// An algorithm converts its inputs to the element types that it computes with and accumulates at its own type, so
    /// its inputs are contracted as they are, like in JAX. Converting them to the accumulation type first would round
    /// them before the algorithm does (e.g., `i16` inputs at an `f16` accumulation type, which the `F32_F32_F32` preset
    /// contracts at `f32`). Only inputs of different element types are converted, because a `dot` requires one input
    /// type. Each is converted to the type that the algorithm computes with for it, and when those types still differ,
    /// the rounded inputs are converted to their promotion (e.g., an `i32` input of the `BF16_BF16_F32` preset is
    /// rounded to `bf16` before it meets an `f32` input at `f32`). A floating-point accumulation type is then produced
    /// by the `dot` itself. Every other one is converted from the type that the algorithm accumulates at, which keeps
    /// the `dot` differentiable, and a complex one is represented by the type of its components until the output (refer
    /// to [`Self::accumulation_type()`]). The algorithm is validated for the element types of inputs of different
    /// element types before they are converted.
    fn contract<V: Clone + Typed<Type = ArrayType>>(
        &self,
        lhs: &V,
        rhs: &V,
        dimensions: &DotDimensionNumbers,
        output_sharding: Option<&Sharding>,
    ) -> Result<V, ProgramError>
    where
        S: EinsumSteps<V>,
    {
        let Some(accumulation_type) = self.accumulation_type else {
            return self.steps.contract(lhs, rhs, dimensions, None, output_sharding);
        };

        let lhs_type = lhs.r#type().data_type();
        let rhs_type = rhs.r#type().data_type();
        let is_native_f8_pair = is_native_f8_dot_type(lhs_type) && is_native_f8_dot_type(rhs_type);
        if !matches!(self.precision, DotPrecision::Inputs { .. }) {
            let (lhs, rhs, lhs_type, rhs_type) = if lhs_type == rhs_type || is_native_f8_pair {
                (lhs.clone(), rhs.clone(), lhs_type, rhs_type)
            } else {
                // The algorithm is validated for the element types that the two inputs have, because the conversions
                // below would otherwise hide an input that it does not support (e.g., a complex input, or an input of
                // the `Any_F8` presets that is not an 8-bit floating-point type).
                self.precision.validate(EINSUM_NAME, lhs_type, rhs_type)?;

                // Each input is first converted to the type that the algorithm computes with for it, which rounds
                // it like the algorithm does. Those types differ only when the algorithm supports both input types
                // or rounds its two inputs differently, and the rounded inputs are then converted to the promotion
                // of the two, which loses nothing that the algorithm keeps.
                let (lhs_type, rhs_type, _) = self.precision.computation_types(lhs_type, rhs_type, accumulation_type);
                let lhs = self.convert(lhs.clone(), lhs_type)?;
                let rhs = self.convert(rhs.clone(), rhs_type)?;
                if lhs_type == rhs_type || (is_native_f8_dot_type(lhs_type) && is_native_f8_dot_type(rhs_type)) {
                    (lhs, rhs, lhs_type, rhs_type)
                } else {
                    let common_type = DataType::promoted(&[lhs_type, rhs_type]).unwrap_or(accumulation_type);
                    (self.convert(lhs, common_type)?, self.convert(rhs, common_type)?, common_type, common_type)
                }
            };

            if accumulation_type.is_floating_point() {
                return self.steps.contract(&lhs, &rhs, dimensions, Some(accumulation_type), output_sharding);
            }

            let result_type = self.precision.computation_types(lhs_type, rhs_type, accumulation_type).2;
            let output = self.steps.contract(&lhs, &rhs, dimensions, Some(result_type), output_sharding)?;
            let accumulation_type = self.accumulation_type(result_type, accumulation_type);
            return self.convert(output, accumulation_type);
        }

        let (converts_inputs, converts_output) = if lhs_type != rhs_type {
            (!is_native_f8_pair, false)
        } else if is_dot_accumulation_type(lhs_type, accumulation_type) {
            (false, false)
        } else if lhs_type.is_floating_point() {
            (accumulation_type.is_complex(), !accumulation_type.is_complex())
        } else if lhs_type.is_complex() && accumulation_type.is_complex() {
            (lhs_type.is_promotable_to(accumulation_type), false)
        } else if lhs_type.is_complex() {
            (false, accumulation_type.bit_width() >= lhs_type.bit_width() / 2)
        } else if lhs_type.is_integer() || lhs_type == DataType::Boolean {
            (accumulation_type.is_numeric() && accumulation_type.bit_width() >= lhs_type.bit_width(), false)
        } else {
            (false, false)
        };

        if converts_inputs {
            let lhs = self.convert(lhs.clone(), accumulation_type)?;
            let rhs = self.convert(rhs.clone(), accumulation_type)?;
            self.steps.contract(&lhs, &rhs, dimensions, Some(accumulation_type), output_sharding)
        } else if converts_output {
            let output = self.steps.contract(lhs, rhs, dimensions, None, output_sharding)?;
            self.convert(output, accumulation_type)
        } else {
            self.steps.contract(lhs, rhs, dimensions, Some(accumulation_type), output_sharding)
        }
    }
}

/// State of the exhaustive and branching path searches, which explore contractions in ascending input-identifier
/// order. Each cached assessment includes the labels needed by the output and the other remaining inputs, because
/// those labels determine both the contraction's result and its cost.
struct PathSearch<'o> {
    /// Labels of the output of the einsum.
    output: &'o BTreeSet<char>,

    /// Extent of every label.
    sizes: &'o BTreeMap<char, u128>,

    /// Labels of every input and of every intermediate result on the current path, indexed by their identifiers.
    /// Identifiers are never reused (i.e., they are in static single assignment form).
    inputs: Vec<BTreeSet<char>>,

    /// Pairwise contractions of the current path.
    path: Vec<(usize, usize)>,

    /// Number of scalar operations and largest intermediate size of the best complete path found so far.
    best: Option<(u128, u128)>,

    /// Best complete path found so far.
    best_path: Vec<(usize, usize)>,

    /// Fewest scalar operations with which any explored path reached each depth, which the branching search uses to
    /// abandon paths that fall far behind.
    best_progress: HashMap<usize, u128>,

    /// Result labels and scalar operation count, keyed by both input label sets and their required result labels.
    result_cache: HashMap<(BTreeSet<char>, BTreeSet<char>, BTreeSet<char>), (BTreeSet<char>, u128)>,
}

impl<'o> PathSearch<'o> {
    /// Creates the state of a search over `inputs`.
    fn new(inputs: &[BTreeSet<char>], output: &'o BTreeSet<char>, sizes: &'o BTreeMap<char, u128>) -> Self {
        Self {
            output,
            sizes,
            inputs: inputs.to_vec(),
            path: Vec::new(),
            best: None,
            best_path: Vec::new(),
            best_progress: HashMap::new(),
            result_cache: HashMap::new(),
        }
    }

    /// Returns the result labels and scalar operation count of contracting two remaining inputs. Only the labels
    /// needed by the output or another remaining input survive, and that context is part of the cache key.
    fn assess(&mut self, remaining: &BTreeSet<usize>, first: usize, second: usize) -> (BTreeSet<char>, u128) {
        let either = &self.inputs[first] | &self.inputs[second];
        let needed = remaining
            .iter()
            .filter(|input| **input != first && **input != second)
            .flat_map(|input| &self.inputs[*input])
            .chain(self.output)
            .copied()
            .collect::<BTreeSet<_>>();
        let result_labels = &either & &needed;
        let key = (self.inputs[first].clone(), self.inputs[second].clone(), result_labels.clone());
        if let Some(result) = self.result_cache.get(&key) {
            return result.clone();
        }
        let has_inner_product =
            self.inputs[first].intersection(&self.inputs[second]).any(|label| !result_labels.contains(label));
        let flops = either
            .iter()
            .fold(1u128, |size, label| size.saturating_mul(self.sizes[label]))
            .saturating_mul(if has_inner_product { 2 } else { 1 });
        let result = (result_labels, flops);
        self.result_cache.insert(key, result.clone());
        result
    }

    /// Returns the remaining input identifiers after replacing two inputs with the next intermediate result.
    fn contracted(&self, remaining: &BTreeSet<usize>, first: usize, second: usize) -> BTreeSet<usize> {
        let mut remaining = remaining.clone();
        remaining.remove(&first);
        remaining.remove(&second);
        remaining.insert(self.inputs.len());
        remaining
    }

    /// Returns pairs of remaining inputs in ascending identifier order, with each smaller identifier first.
    fn candidates(remaining: &BTreeSet<usize>) -> Vec<(usize, usize)> {
        let remaining = remaining.iter().copied().collect::<Vec<_>>();
        (0..remaining.len())
            .flat_map(|first| (first + 1..remaining.len()).map(move |second| (first, second)))
            .map(|(first, second)| (remaining[first], remaining[second]))
            .collect()
    }

    /// Explores every pairwise contraction of the `remaining` inputs, keeping the first complete path with the fewest
    /// scalar operations, like `_optimal_iterate` does.
    fn iterate_optimal(&mut self, remaining: &BTreeSet<usize>, flops: u128) {
        if remaining.len() == 1 {
            self.best = Some((flops, 0));
            self.best_path = self.path.clone();
            return;
        }
        for (first, second) in Self::candidates(remaining) {
            let (result, result_flops) = self.assess(remaining, first, second);
            let flops = flops.saturating_add(result_flops);
            if self.best.is_some_and(|(best_flops, _)| flops >= best_flops) {
                continue;
            }
            let contracted = self.contracted(remaining, first, second);
            self.path.push((first, second));
            self.inputs.push(result);
            self.iterate_optimal(&contracted, flops);
            self.inputs.pop();
            self.path.pop();
        }
    }

    /// Explores the `branch_count` most promising pairwise contractions of the `remaining` inputs, or all of them
    /// without a `branch_count`, like `BranchBound._branch_iterate` does with its default options.
    fn iterate_branch(&mut self, remaining: &BTreeSet<usize>, flops: u128, size: u128, branch_count: Option<usize>) {
        if remaining.len() == 1 {
            self.best = Some((flops, size));
            self.best_path = self.path.clone();
            return;
        }

        // Candidates are ordered by the memory that they free, then by their own scalar operations, and then by the
        // totals of the path that they extend. Outer products are only considered when nothing else is left.
        let depth = self.inputs.len();
        let mut candidates = Vec::new();
        for only_connected in [true, false] {
            for (first, second) in Self::candidates(remaining) {
                if only_connected && self.inputs[first].is_disjoint(&self.inputs[second]) {
                    continue;
                }
                let (result, result_flops) = self.assess(remaining, first, second);
                let result_size = result.iter().fold(1u128, |size, label| size.saturating_mul(self.sizes[label]));
                let new_flops = flops.saturating_add(result_flops);
                let new_size = size.max(result_size);
                if self.best.is_some_and(|best| (new_flops, new_size) >= best) {
                    continue;
                }

                // A path is abandoned once it needs more than four times the scalar operations of the best path
                // that reached this depth so far, which depends on the order in which candidates are assessed.
                match self.best_progress.get(&depth) {
                    Some(progress) if new_flops >= *progress => {
                        if new_flops > progress.saturating_mul(4) {
                            continue;
                        }
                    }
                    _ => {
                        self.best_progress.insert(depth, new_flops);
                    }
                }
                let first_size =
                    self.inputs[first].iter().fold(1u128, |size, label| size.saturating_mul(self.sizes[label]));
                let second_size =
                    self.inputs[second].iter().fold(1u128, |size, label| size.saturating_mul(self.sizes[label]));
                let cost = i128::try_from(result_size)
                    .unwrap_or(i128::MAX)
                    .saturating_sub(i128::try_from(first_size).unwrap_or(i128::MAX))
                    .saturating_sub(i128::try_from(second_size).unwrap_or(i128::MAX));
                candidates.push((cost, result_flops, new_flops, new_size, first, second, result));
            }
            if !candidates.is_empty() {
                break;
            }
        }

        candidates.sort_by(|left, right| {
            (left.0, left.1, left.2, left.3, left.4, left.5)
                .cmp(&(right.0, right.1, right.2, right.3, right.4, right.5))
        });

        for (_, _, new_flops, new_size, first, second, result) in
            candidates.into_iter().take(branch_count.unwrap_or(usize::MAX))
        {
            let contracted = self.contracted(remaining, first, second);
            self.path.push((first, second));
            self.inputs.push(result);
            self.iterate_branch(&contracted, new_flops, new_size, branch_count);
            self.inputs.pop();
            self.path.pop();
        }
    }
}

/// Node of a contraction tree built by [`EinsumPathStrategy::dynamic_programming_path`], representing an input or
/// a contraction of its children. A contraction of one child reduces it on its own. The nodes of all trees are kept
/// in one list and name their children by their positions in it, so that trees of any depth are built, shared, and
/// dropped without recursion. The tree that combines unconnected inputs is as deep as their number, which can be
/// many thousands.
enum ContractionNode {
    /// Input of the einsum with the provided position.
    Input(usize),

    /// Contraction of the nodes at the provided positions.
    Contraction(Vec<usize>),
}

/// Best contractions found by [`EinsumPathStrategy::dynamic_programming_path`] for subsets of a given size, ordered by
/// when each subset was first reached, which decides between equally cheap contractions. A subset is a bitmap of input
/// positions, and it maps to the labels of its result, its scalar operation count, and the position of the
/// [`ContractionNode`] at the root of its tree.
#[derive(Default)]
struct ContractionTable {
    /// Entries in the order in which their subsets were first reached.
    entries: Vec<(u128, BTreeSet<char>, u128, usize)>,

    /// Position in [`Self::entries`] of every subset.
    positions: HashMap<u128, usize>,
}

impl ContractionTable {
    /// Returns the scalar operation count of the best contraction found for `subset`, if any.
    fn cost(&self, subset: u128) -> Option<u128> {
        self.positions.get(&subset).map(|position| self.entries[*position].2)
    }

    /// Records a contraction of `subset`, replacing an earlier one in place.
    fn insert(&mut self, subset: u128, labels: BTreeSet<char>, cost: u128, tree: usize) {
        match self.positions.get(&subset) {
            Some(position) => self.entries[*position] = (subset, labels, cost, tree),
            None => {
                self.positions.insert(subset, self.entries.len());
                self.entries.push((subset, labels, cost, tree));
            }
        }
    }
}

/// Returns the element type that inputs of the provided types are promoted to, or [`None`] if they all have one
/// element type and need no promotion. The promotion is the one of the elementwise operations.
fn promoted_type(input_types: &[ArrayType]) -> Result<Option<DataType>, TypeError> {
    let mut data_types = input_types.iter().map(ArrayType::data_type).collect::<Vec<_>>();
    data_types.dedup();
    if data_types.len() <= 1 {
        return Ok(None);
    }
    DataType::promoted(&data_types).map(Some).map_err(|_| {
        data_types.sort_by_key(ToString::to_string);
        data_types.dedup();
        let data_types = data_types.iter().map(|data_type| format!("`{data_type}`")).collect::<Vec<_>>().join(", ");
        TypeError::invalid(format!(
            "`{EINSUM_NAME}` inputs have the element types {data_types}, which promote to no common type, \
             so they require an accumulation type",
        ))
    })
}

/// Returns the extent of every label of an einsum whose inputs have the provided labels and types, validating that each
/// label provably has one extent across the inputs that contain it. An input may have extent one where another has a
/// different extent, in which case its axis is removed before the two are contracted, but the axes of a label that one
/// input repeats must provably have equal extents, because their diagonal is taken. The extent of a label is the one of
/// its axes that do not have extent one.
fn label_extents(input_names: &[Vec<char>], input_types: &[ArrayType]) -> Result<BTreeMap<char, Dimension>, TypeError> {
    let mut extents = BTreeMap::<char, Dimension>::new();
    for (index, (names, input_type)) in input_names.iter().zip(input_types).enumerate() {
        let mut input_extents = BTreeMap::<char, Dimension>::new();
        for (axis, name) in names.iter().enumerate() {
            let extent = input_type.dimension(axis);
            if input_extents.get(name).is_some_and(|other| !other.has_equal_extents(&extent)) {
                return Err(TypeError::invalid(format!(
                    "`{EINSUM_NAME}` label `{name}` is repeated in input {index} of type `{input_type}` along axes \
                     with different extents",
                )));
            }
            input_extents.insert(*name, extent.clone());
            match extents.get(name) {
                Some(other) if other.has_equal_extents(&extent) || extent.bounds().extent() == Some(1) => {}
                Some(other) if other.bounds().extent() != Some(1) => {
                    return Err(TypeError::invalid(format!(
                        "`{EINSUM_NAME}` label `{name}` has extent `{extent}` in input {index} but extent `{other}` \
                         in an earlier input",
                    )));
                }
                _ => {
                    extents.insert(*name, extent);
                }
            }
        }
    }
    Ok(extents)
}

/// Returns `sharding`, which describes axes with the labels `output_names`, in the order of the labels `names`,
/// which are a permutation of `output_names`.
fn sharding_in_order(sharding: &Sharding, names: &[char], output_names: &[char]) -> Result<Sharding, ProgramError> {
    if names == output_names {
        return Ok(sharding.clone());
    }
    let permutation = names
        .iter()
        .map(|name| output_names.iter().position(|other| other == name).unwrap())
        .collect::<Vec<_>>();
    sharding.transpose(permutation)
}

/// Returns how often each label appears in `names`, in the order of their first appearances.
fn count_names(names: &[char]) -> Vec<(char, usize)> {
    let mut counts = Vec::<(char, usize)>::new();
    for name in names {
        match counts.iter_mut().find(|(other, _)| other == name) {
            Some((_, count)) => *count += 1,
            None => counts.push((*name, 1)),
        }
    }
    counts
}

/// Returns the symbol with the provided index in the sequence of label symbols of `opt_einsum` (i.e., `a` through `z`,
/// then `A` through `Z`, and then the Unicode characters from `À` on in the order of their code points), or [`None`]
/// after the last Unicode character. Every index has its own symbol. The sequence skips the surrogate code points,
/// which are not characters, where `opt_einsum` produces them for the indices from 55,156 to 55,295. The symbols
/// from there on therefore have other code points than in `opt_einsum`, but the same order.
fn einsum_symbol(index: usize) -> Option<char> {
    const BASE: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
    const SURROGATES: std::ops::Range<u32> = 0xD800..0xE000;

    match BASE.get(index) {
        Some(symbol) => Some(*symbol as char),
        None => {
            let code_point = u32::try_from(index).ok()?.checked_add(140)?;
            let skipped = if code_point < SURROGATES.start { 0 } else { SURROGATES.len() as u32 };
            char::from_u32(code_point.checked_add(skipped)?)
        }
    }
}

#[cfg(test)]
mod tests {
    use half::{bf16, f16};
    use indoc::{formatdoc, indoc};
    use pretty_assertions::assert_eq;

    use crate::arrays::{
        Array, ArrayIrOperation, ArrayIrValue, ArrayOperation, Complex, DimensionBounds, DimensionValue,
        DimensionVariable, LogicalMesh, MeshAxis, MeshAxisType, Shape, ShardingDimension,
    };
    use crate::axes::NamedAxis;
    use crate::batching::{BatchAxis, batch};
    use crate::contexts::EagerContext;
    use crate::differentiation::differentiate_at;
    use crate::macros::check_gradient;
    use crate::operations::arithmetic::{Add, Mul};
    use crate::operations::dot::{DotAlgorithm, DotAlgorithmPreset};
    use crate::partial::{PartialEvaluationOutput, PartialValue};
    use crate::programs::Provenance;
    use crate::tracing::{DomainTracer, DomainTracingContext, Trace};

    use super::*;

    type ArrayContext = EagerContext<Array, ArrayOperation<Array>>;

    /// Creates the input at position `index` of the reference einsums, which holds `((v * (index + 2)) % 7) - 3` for
    /// its row-major positions `v`, so that every reference result is an exactly representable integer.
    fn reference_input(index: usize, shape: &[usize]) -> Array {
        let count = shape.iter().product::<usize>();
        let values = (0..count).map(|value| ((value * (index + 2)) % 7) as f64 - 3.0).collect::<Vec<_>>();
        Array::from_elements(ArrayType::new_static(DataType::F64, shape.to_vec()), &values).unwrap()
    }

    /// Returns the [`EinsumLabel`]s of the characters of `text`.
    fn named_labels(text: &str) -> Vec<EinsumLabel> {
        text.chars().map(EinsumLabel::from).collect()
    }

    /// Returns the [`EinsumPathStep`]s of the provided positions or pairs of positions.
    fn steps<S: Copy + Into<EinsumPathStep>>(steps: &[S]) -> Vec<EinsumPathStep> {
        steps.iter().map(|step| (*step).into()).collect()
    }

    /// Returns [`ArrayType`]s of `data_type` with the provided static shapes.
    fn static_types(data_type: DataType, shapes: &[&[usize]]) -> Vec<ArrayType> {
        shapes.iter().map(|shape| ArrayType::new_static(data_type, shape.to_vec())).collect()
    }

    /// Plans `subscripts` for `f32` inputs with the provided static shapes and the default options.
    fn static_plan(subscripts: &str, shapes: &[&[usize]]) -> Result<EinsumPlan, ProgramError> {
        let specification = subscripts.parse::<EinsumSpecification>().unwrap();
        specification.plan(&static_types(DataType::F32, shapes), &EinsumOptions::new())
    }

    /// Plans `subscripts` for `f32` inputs with the provided static shapes and returns the selected path.
    fn planned_path(subscripts: &str, shapes: &[&[usize]], strategy: EinsumPathStrategy) -> Vec<EinsumPathStep> {
        let specification = subscripts.parse::<EinsumSpecification>().unwrap();
        specification
            .plan(&static_types(DataType::F32, shapes), &EinsumOptions::new().with_path_strategy(strategy))
            .unwrap()
            .path()
            .to_vec()
    }

    /// Counts scalar operations and the largest intermediate of a validated path. A contraction multiplies each
    /// combination of its labels and adds when it eliminates a shared label. A unary reduction only adds.
    fn path_cost(plan: &EinsumPlan) -> (u128, u128) {
        let mut extents = BTreeMap::<char, u128>::new();
        for (labels, input_type) in plan.input_labels().iter().zip(&plan.input_types) {
            for (label, dimension) in labels.iter().zip(input_type.shape().dimensions()) {
                let extent = dimension.value().unwrap() as u128;
                extents
                    .entry(*label)
                    .and_modify(|other| {
                        if *other == 1 {
                            *other = extent;
                        }
                    })
                    .or_insert(extent);
            }
        }
        let mut cost = (0u128, 0u128);
        for step in &plan.steps {
            let labels = step.input_names.iter().flatten().copied().collect::<BTreeSet<_>>();
            let size = labels.iter().fold(1u128, |size, label| size.saturating_mul(extents[label]));
            let factor = match step.input_names.as_slice() {
                [lhs, rhs] if step.contracted_names.iter().any(|label| lhs.contains(label) && rhs.contains(label)) => 2,
                [_] if step.contracted_names.is_empty() => 0,
                _ => 1,
            };
            cost.0 = cost.0.saturating_add(size.saturating_mul(factor));
            let result_size = step.result_names.iter().fold(1u128, |size, label| size.saturating_mul(extents[label]));
            cost.1 = cost.1.max(result_size);
        }
        cost
    }

    #[test]
    fn test_einsum_label_from_index() {
        assert_eq!(EinsumLabel::from_index(0), Some(EinsumLabel::Named('A')));
        assert_eq!(EinsumLabel::from_index(25), Some(EinsumLabel::Named('Z')));
        assert_eq!(EinsumLabel::from_index(26), Some(EinsumLabel::Named('a')));
        assert_eq!(EinsumLabel::from_index(51), Some(EinsumLabel::Named('z')));
        assert_eq!(EinsumLabel::from_index(52), Some(EinsumLabel::Named('À')));

        // Characters that are not alphabetic are skipped (e.g., `×` between `Ö` and `Ø`), so that every label is
        // accepted by a specification.
        assert_eq!(EinsumLabel::from_index(74), Some(EinsumLabel::Named('Ö')));
        assert_eq!(EinsumLabel::from_index(75), Some(EinsumLabel::Named('Ø')));

        // Labels are ordered like their indices, which is the order of an implicit output, and there are fewer labels
        // than indices.
        let labels = (0..200).flat_map(EinsumLabel::from_index).collect::<Vec<_>>();
        assert_eq!(labels.len(), 200);
        assert!(labels.is_sorted());
        assert_eq!(EinsumLabel::from_index(usize::MAX), None);
    }

    #[test]
    fn test_einsum_label_display() {
        assert_eq!(EinsumLabel::Named('q').to_string(), "q");
        assert_eq!(EinsumLabel::Ellipsis.to_string(), "...");
        assert_eq!(format!("{:?}", EinsumLabel::Named('q')), "Named('q')");
    }

    #[test]
    fn test_einsum_label_conversions() {
        assert_eq!(EinsumLabel::from('q'), EinsumLabel::Named('q'));
    }

    #[test]
    fn test_einsum_specification_from_labels() {
        let specification =
            EinsumSpecification::from_labels(vec![named_labels("ij"), named_labels("jk")], Some(named_labels("ik")))
                .unwrap();
        assert_eq!(specification.inputs(), &[named_labels("ij"), named_labels("jk")]);
        assert_eq!(specification.output(), Some(named_labels("ik").as_slice()));
        assert_eq!(specification.to_string(), "ij,jk->ik");

        // The implicit form has no output, and integer label lists map to letters.
        let indices = |indices: &[usize]| indices.iter().flat_map(|index| EinsumLabel::from_index(*index)).collect();
        let implicit = EinsumSpecification::from_labels(vec![indices(&[0, 1]), indices(&[1, 2])], None).unwrap();
        assert_eq!(implicit.output(), None);
        assert_eq!(implicit.to_string(), "AB,BC");
        let ellipsis = vec![EinsumLabel::Ellipsis, EinsumLabel::Named('i')];
        let batched = EinsumSpecification::from_labels(vec![ellipsis], Some(vec![EinsumLabel::Ellipsis]));
        assert_eq!(batched.unwrap().to_string(), "...i->...");

        // Every label that an index denotes is accepted.
        let labels = (0..200).flat_map(EinsumLabel::from_index).collect::<Vec<_>>();
        let indexed = EinsumSpecification::from_labels(vec![labels.clone()], Some(labels.clone())).unwrap();
        assert_eq!(indexed.inputs(), std::slice::from_ref(&labels));
        assert_eq!(indexed.output(), Some(labels.as_slice()));

        // Every other character is a label, like in JAX.
        let symbols = EinsumSpecification::from_labels(vec![named_labels("i1"), named_labels("_😀")], None).unwrap();
        assert_eq!(symbols.to_string(), "i1,_😀");

        // Invalid label lists are rejected with the offending label.
        assert_eq!(
            EinsumSpecification::from_labels(Vec::new(), None),
            Err(TypeError::invalid("`einsum` subscripts must have at least one input")),
        );
        for label in [',', '-', '>', '.', ' ', '\t'] {
            assert_eq!(
                EinsumSpecification::from_labels(vec![vec!['i'.into(), label.into()]], None),
                Err(TypeError::invalid(format!("`einsum` subscripts contain the invalid label `{label}`"))),
            );
        }
        assert_eq!(
            EinsumSpecification::from_labels(vec![vec![EinsumLabel::Ellipsis, EinsumLabel::Ellipsis]], None),
            Err(TypeError::invalid("`einsum` subscripts contain more than one ellipsis in one subscript")),
        );
        assert_eq!(
            EinsumSpecification::from_labels(vec![named_labels("ij")], Some(named_labels("ii"))),
            Err(TypeError::invalid("`einsum` output label `i` appears more than once")),
        );
        assert_eq!(
            EinsumSpecification::from_labels(vec![named_labels("ij")], Some(named_labels("ik"))),
            Err(TypeError::invalid("`einsum` output label `k` does not appear in any input")),
        );
    }

    #[test]
    fn test_einsum_specification_inputs() {
        // The inputs keep their labels in order, including an ellipsis and the empty subscript of a rank-0 input.
        let specification = "ij,jk->ik".parse::<EinsumSpecification>().unwrap();
        assert_eq!(specification.inputs(), &[named_labels("ij"), named_labels("jk")]);
        let specification = "i...j,->...".parse::<EinsumSpecification>().unwrap();
        assert_eq!(
            specification.inputs(),
            &[vec![EinsumLabel::Named('i'), EinsumLabel::Ellipsis, EinsumLabel::Named('j')], Vec::new()],
        );
    }

    #[test]
    fn test_einsum_specification_output() {
        // An explicit output holds its labels, which may be none, and the implicit form has no output.
        let output = |subscripts: &str| subscripts.parse::<EinsumSpecification>().unwrap().output().map(<[_]>::to_vec);
        assert_eq!(output("ij,jk->ik"), Some(named_labels("ik")));
        assert_eq!(output("...i->..."), Some(vec![EinsumLabel::Ellipsis]));
        assert_eq!(output("ij->"), Some(Vec::new()));
        assert_eq!(output("ij,jk"), None);
    }

    #[test]
    fn test_einsum_specification_plan() {
        // An implicit output orders its labels by their characters, like JAX does for integer labels, so the labels
        // `[26, 0]` of a matrix denote its transpose, and labels that are not letters are ordered by their code points.
        let indices = |indices: &[usize]| indices.iter().flat_map(|index| EinsumLabel::from_index(*index)).collect();
        let transposed = EinsumSpecification::from_labels(vec![indices(&[26, 0])], None).unwrap();
        let matrix_type = ArrayType::new_static(DataType::F64, [2, 3]);
        let transposed_plan = transposed.plan(std::slice::from_ref(&matrix_type), &EinsumOptions::new()).unwrap();
        assert_eq!(transposed_plan.output_labels(), &['A', 'a']);
        assert_eq!(transposed_plan.output_type(), Ok(ArrayType::new_static(DataType::F64, [3, 2])));
        let symbols = EinsumSpecification::from_labels(vec![named_labels("i1"), named_labels("_😀")], None).unwrap();
        let symbols_plan = symbols.plan(&static_types(DataType::F32, &[&[2, 3], &[4, 5]]), &EinsumOptions::new());
        assert_eq!(symbols_plan.unwrap().output_labels(), ['1', '_', 'i', '😀']);

        // Both first contractions of neighboring inputs below take 48 scalar operations, and the path starts with the
        // one whose intermediate result is smaller (i.e., `3 × 2` rather than `2 × 4`), which also makes the second
        // contraction cheaper.
        let chain_plan = static_plan("ij,jk,kl->il", &[&[2, 3], &[3, 4], &[4, 2]]).unwrap();
        assert_eq!(chain_plan.path(), steps(&[(1, 2), (0, 1)]));
        assert_eq!(path_cost(&chain_plan), (72, 6));
        let left_to_right = EinsumOptions::new().with_path_strategy(EinsumPathStrategy::explicit([(0, 1), (0, 1)]));
        let left_to_right_plan = chain_plan.specification().plan(&chain_plan.input_types, &left_to_right).unwrap();
        assert_eq!(path_cost(&left_to_right_plan), (80, 8));

        // The number of inputs and their ranks must match the subscripts.
        assert_eq!(
            static_plan("ij,jk", &[&[2, 3]]),
            Err(ProgramError::Type(TypeError::invalid("`einsum` subscripts `ij,jk` have 2 inputs but got 1"))),
        );
        assert_eq!(
            static_plan("ij,jk", &[&[2, 3], &[3]]),
            Err(ProgramError::Type(TypeError::invalid(
                "`einsum` subscript 1 of `ij,jk` does not match the rank 1 of its input",
            ))),
        );
        assert_eq!(
            static_plan("...ij", &[&[3]]),
            Err(ProgramError::Type(TypeError::invalid(
                "`einsum` subscript 0 of `...ij` does not match the rank 1 of its input",
            ))),
        );

        // Inputs of different element types are promoted to their common type, and element types without one need
        // an accumulation type.
        let specification = "ij,jk".parse::<EinsumSpecification>().unwrap();
        let mixed = [ArrayType::new_static(DataType::F32, [2, 3]), ArrayType::new_static(DataType::F64, [3, 4])];
        assert_eq!(
            specification.plan(&mixed, &EinsumOptions::new()).unwrap().output_type(),
            Ok(ArrayType::new_static(DataType::F64, [2, 4])),
        );
        let unpromotable =
            [ArrayType::new_static(DataType::F8E5M2, [2, 3]), ArrayType::new_static(DataType::F32, [3, 4])];
        assert_eq!(
            specification.plan(&unpromotable, &EinsumOptions::new()),
            Err(ProgramError::Type(TypeError::invalid(
                "`einsum` inputs have the element types `f32`, `f8e5m2`, which promote to no common type, so they \
                 require an accumulation type",
            ))),
        );
        assert_eq!(
            specification
                .plan(&unpromotable, &EinsumOptions::new().with_accumulation_type(DataType::F32))
                .unwrap()
                .output_type(),
            Ok(ArrayType::new_static(DataType::F32, [2, 4])),
        );

        // Every label has one extent, except for inputs of extent one, which are broadcast.
        assert_eq!(static_plan("ij,jk", &[&[2, 1], &[3, 4]]).unwrap().path(), steps(&[(0, 1)]));
        assert_eq!(
            static_plan("ij,jk", &[&[2, 3], &[4, 5]]),
            Err(ProgramError::Type(TypeError::invalid(
                "`einsum` label `j` has extent `4` in input 1 but extent `3` in an earlier input",
            ))),
        );
        assert_eq!(
            static_plan("ii", &[&[1, 3]]),
            Err(ProgramError::Type(TypeError::invalid(
                "`einsum` label `i` is repeated in input 0 of type `f32[1, 3]` along axes with different extents",
            ))),
        );

        // A dynamic extent takes part in the path search as the largest extent that its bounds admit, which selects
        // another path below than extent 8 does.
        let bounded = |lower: usize, upper: Option<usize>| {
            let dynamic_extent =
                Dimension::Dynamic(DimensionVariable::new("n", DimensionBounds::new(lower, upper).unwrap()));
            let types = [
                ArrayType::new(DataType::F32, Shape::new(vec![10.into(), dynamic_extent.clone()])),
                ArrayType::new(DataType::F32, Shape::new(vec![dynamic_extent, 10.into()])),
                ArrayType::new_static(DataType::F32, [10, 6]),
            ];
            "ij,jk,kl->il".parse::<EinsumSpecification>().unwrap().plan(&types, &EinsumOptions::new()).unwrap()
        };
        let static_path = |extent: usize| {
            planned_path("ij,jk,kl->il", &[&[10, extent], &[extent, 10], &[10, 6]], EinsumPathStrategy::Auto)
        };
        assert_eq!(bounded(0, Some(1001)).path(), static_path(1000));
        assert_ne!(static_path(1000), static_path(8));
        assert_eq!(bounded(1000, None).path(), static_path(1000));

        // An extent without an upper bound counts as extent 8, and labels must share the same dynamic extent.
        let extent = |name: &str| Dimension::Dynamic(DimensionVariable::new(name, DimensionBounds::unbounded()));
        let dynamic = |dimensions: Vec<Dimension>| ArrayType::new(DataType::F32, Shape::new(dimensions));
        let chain = "ij,jk,kl->il".parse::<EinsumSpecification>().unwrap();
        let dynamic_extent = extent("n");
        let dynamic_types = [
            dynamic(vec![2.into(), dynamic_extent.clone()]),
            dynamic(vec![dynamic_extent.clone(), 2.into()]),
            dynamic(vec![2.into(), 9.into()]),
        ];
        assert_eq!(
            chain.plan(&dynamic_types, &EinsumOptions::new()).unwrap().path(),
            chain
                .plan(&static_types(DataType::F32, &[&[2, 8], &[8, 2], &[2, 9]]), &EinsumOptions::new())
                .unwrap()
                .path(),
        );
        assert_eq!(
            chain.plan(
                &[
                    dynamic(vec![2.into(), dynamic_extent]),
                    dynamic(vec![extent("m"), 2.into()]),
                    dynamic_types[2].clone(),
                ],
                &EinsumOptions::new(),
            ),
            Err(ProgramError::Type(TypeError::invalid(
                "`einsum` label `j` has extent `m` in input 1 but extent `n` in an earlier input",
            ))),
        );
    }

    #[test]
    fn test_einsum_specification_display() {
        for subscripts in ["ij,jk->ik", "ij,jk", "...ij,...jk->...ik", "i...j->j...i", ",i->i", "ii->"] {
            assert_eq!(subscripts.parse::<EinsumSpecification>().unwrap().to_string(), subscripts);
        }
        assert_eq!(
            format!("{:?}", "i->".parse::<EinsumSpecification>().unwrap()),
            "EinsumSpecification { inputs: [[Named('i')]], output: Some([]) }",
        );
    }

    #[test]
    fn test_einsum_specification_from_str() {
        let specification = " ij , jk -> ik ".parse::<EinsumSpecification>().unwrap();
        assert_eq!(specification.inputs(), &[named_labels("ij"), named_labels("jk")]);
        assert_eq!(specification.output(), Some(named_labels("ik").as_slice()));

        // All whitespace is ignored, including tabs and line breaks.
        let parse = |subscripts: &str| subscripts.parse::<EinsumSpecification>();
        assert_eq!(parse("i\tj,\njk->\r\nik"), parse("ij,jk->ik"));

        // An ellipsis may appear anywhere in a subscript, an empty subscript denotes a rank-0 input or output, and
        // the implicit form has no output.
        let specification = "i...j,->...".parse::<EinsumSpecification>().unwrap();
        let ellipsis = vec![EinsumLabel::Named('i'), EinsumLabel::Ellipsis, EinsumLabel::Named('j')];
        assert_eq!(specification.inputs(), &[ellipsis, Vec::new()]);
        assert_eq!(specification.output(), Some([EinsumLabel::Ellipsis].as_slice()));
        assert_eq!("ij,jk".parse::<EinsumSpecification>().unwrap().output(), None);
        assert_eq!("ij->".parse::<EinsumSpecification>().unwrap().output(), Some([].as_slice()));

        // Malformed subscripts are rejected.
        let invalid_ellipsis = "`einsum` subscripts contain an invalid ellipsis in `i..j`";
        assert_eq!(parse("i..j"), Err(TypeError::invalid(invalid_ellipsis)));
        assert_eq!(parse("i."), Err(TypeError::invalid("`einsum` subscripts contain an invalid ellipsis in `i.`")));
        assert_eq!(
            parse("...i...->i"),
            Err(TypeError::invalid("`einsum` subscripts contain more than one ellipsis in one subscript")),
        );
        for subscripts in ["ij->ik->k", "ij-jk", "ij>jk", "i->j,k"] {
            assert_eq!(
                parse(subscripts),
                Err(TypeError::invalid("`einsum` subscripts must contain at most one `->`, after all of the inputs")),
            );
        }

        // Digits, punctuation, and symbols are labels, like in JAX.
        for subscripts in ["i2,2j", "0,0->", "_,_->", "😀,😀->", "%(,(*->%*", "...0,0->..."] {
            assert_eq!(parse(subscripts).unwrap().to_string(), subscripts);
        }
        assert_eq!(parse("ij->jj"), Err(TypeError::invalid("`einsum` output label `j` appears more than once")));
        assert_eq!(parse("ij->k"), Err(TypeError::invalid("`einsum` output label `k` does not appear in any input")));
    }

    #[test]
    fn test_einsum_path_step_display() {
        // Steps render like Python tuples, so a reduction of one position has a trailing comma.
        assert_eq!(EinsumPathStep::Reduction(2).to_string(), "(2,)");
        assert_eq!(EinsumPathStep::Contraction(1, 0).to_string(), "(1, 0)");
    }

    #[test]
    fn test_einsum_path_step_conversions() {
        assert_eq!(EinsumPathStep::from(3), EinsumPathStep::Reduction(3));
        assert_eq!(EinsumPathStep::from((1, 2)), EinsumPathStep::Contraction(1, 2));
    }

    #[test]
    fn test_einsum_path_strategy_explicit() {
        // An explicit path is used as it is.
        let shapes: &[&[usize]] = &[&[2, 3], &[3, 4], &[4, 5], &[5, 2]];
        assert_eq!(
            planned_path("ij,jk,kl,lm->im", shapes, EinsumPathStrategy::explicit([(2, 3), (0, 1), (0, 1)])),
            steps(&[(2, 3), (0, 1), (0, 1)]),
        );

        // An explicit path must contract every input once with valid positions.
        let chain = "ij,jk,kl,lm->im".parse::<EinsumSpecification>().unwrap();
        let chain_types = static_types(DataType::F32, shapes);
        let plan_chain = |path: Vec<(usize, usize)>| {
            chain.plan(&chain_types, &EinsumOptions::new().with_path_strategy(EinsumPathStrategy::explicit(path)))
        };
        assert_eq!(
            plan_chain(vec![(0, 1), (0, 1)]),
            Err(ProgramError::Type(TypeError::invalid(
                "`einsum` path must leave one remaining input but its 2 steps leave 2 of its 4 inputs",
            ))),
        );
        assert_eq!(
            plan_chain(vec![(0, 1), (0, 3), (0, 1)]),
            Err(ProgramError::Type(TypeError::invalid(
                "`einsum` path step (0, 3) must hold distinct positions among its 3 remaining inputs",
            ))),
        );
        assert_eq!(
            plan_chain(vec![(1, 1), (0, 1), (0, 1)]),
            Err(ProgramError::Type(TypeError::invalid(
                "`einsum` path step (1, 1) must hold distinct positions among its 4 remaining inputs",
            ))),
        );

        // One input takes reductions only, and two inputs take their one contraction in either order.
        assert_eq!(planned_path("ij->ji", &[&[2, 3]], EinsumPathStrategy::explicit([0, 0])), steps(&[0, 0]));
        let shapes: &[&[usize]] = &[&[2, 3], &[3, 4]];
        assert_eq!(planned_path("ij,jk", shapes, EinsumPathStrategy::explicit([(1, 0)])), steps(&[(1, 0)]));
        let product = "ij,jk".parse::<EinsumSpecification>().unwrap();
        let product_types = static_types(DataType::F32, shapes);
        let plan_product =
            |path: EinsumPathStrategy| product.plan(&product_types, &EinsumOptions::new().with_path_strategy(path));
        assert_eq!(
            plan_product(EinsumPathStrategy::Explicit(Vec::new())),
            Err(ProgramError::Type(TypeError::invalid(
                "`einsum` path must leave one remaining input but its 0 steps leave 2 of its 2 inputs",
            ))),
        );

        // A reduction keeps the number of remaining inputs, so reductions alone never finish a path of two inputs,
        // and a path may reduce an input before or after it contracts it.
        assert_eq!(
            plan_product(EinsumPathStrategy::explicit([0, 1])),
            Err(ProgramError::Type(TypeError::invalid(
                "`einsum` path must leave one remaining input but its 2 steps leave 2 of its 2 inputs",
            ))),
        );
        assert_eq!(
            plan_product(EinsumPathStrategy::explicit([2])),
            Err(ProgramError::Type(TypeError::invalid(
                "`einsum` path step (2,) must hold distinct positions among its 2 remaining inputs",
            ))),
        );
        let reduced =
            vec![EinsumPathStep::Reduction(0), EinsumPathStep::Contraction(0, 1), EinsumPathStep::Reduction(0)];
        assert_eq!(plan_product(EinsumPathStrategy::Explicit(reduced.clone())).unwrap().path(), reduced);
    }

    #[test]
    fn test_einsum_path_strategy_select_path() {
        // The default strategy is the automatic one.
        assert_eq!(EinsumPathStrategy::default(), EinsumPathStrategy::Auto);

        // The unoptimized strategy contracts the first two remaining inputs and appends their result, so four inputs
        // are contracted as two pairs whose results are contracted last. Both searches below select another path.
        let shapes: &[&[usize]] = &[&[2, 3], &[3, 4], &[4, 5], &[5, 2]];
        assert_eq!(
            planned_path("ij,jk,kl,lm->im", shapes, EinsumPathStrategy::Unoptimized),
            steps(&[(0, 1), (0, 1), (0, 1)]),
        );
        let searched = steps(&[(2, 3), (1, 2), (0, 1)]);
        assert_eq!(planned_path("ij,jk,kl,lm->im", shapes, EinsumPathStrategy::Optimal), searched);
        assert_eq!(planned_path("ij,jk,kl,lm->im", shapes, EinsumPathStrategy::Greedy), searched);

        // More than sixteen inputs use the randomized search in the high quality strategy.
        let subscripts = (0..18).map(|index| format!("{}{}", (b'a' + index) as char, (b'b' + index) as char));
        let subscripts = format!("{}->as", subscripts.collect::<Vec<_>>().join(","));
        let shapes = vec![&[2usize, 2][..]; 18];
        assert_eq!(
            planned_path(&subscripts, &shapes, EinsumPathStrategy::AutoHighQuality),
            planned_path(&subscripts, &shapes, EinsumPathStrategy::RandomGreedy(128)),
        );

        // The costs of the searches saturate for sizes that no array can have, where they must not overflow.
        let extent = 1usize << 43;
        let shapes: &[&[usize]] = &[&[extent, extent, extent], &[extent, extent, extent, 1], &[1]];
        for strategy in [
            EinsumPathStrategy::Optimal,
            EinsumPathStrategy::DynamicProgramming,
            EinsumPathStrategy::Branch(None),
            EinsumPathStrategy::Greedy,
            EinsumPathStrategy::RandomGreedy(4),
        ] {
            assert_eq!(planned_path("abc,abcd,d->", shapes, strategy.clone()).len(), 2, "{strategy:?}");
        }

        // Counts must be positive.
        let specification = "ab,bc,cd".parse::<EinsumSpecification>().unwrap();
        let input_types = vec![ArrayType::new_static(DataType::F64, [2, 2]); 3];
        let plan = |strategy: EinsumPathStrategy| {
            specification.plan(&input_types, &EinsumOptions::new().with_path_strategy(strategy))
        };
        assert_eq!(
            plan(EinsumPathStrategy::Branch(Some(0))),
            Err(ProgramError::Type(TypeError::invalid(
                "`einsum` path strategy `Branch(Some(0))` requires a positive count",
            ))),
        );
        assert_eq!(
            plan(EinsumPathStrategy::RandomGreedy(0)),
            Err(ProgramError::Type(TypeError::invalid(
                "`einsum` path strategy `RandomGreedy(0)` requires a positive count",
            ))),
        );
    }

    #[test]
    fn test_einsum_path_strategy_select_path_corpus() {
        // A fixed corpus covers repeated labels, implicit outputs, uneven extents, disconnected inputs, and every
        // threshold of the automatic search. Paths are checked for determinism, validity, and numerical behavior
        // rather than the iteration order of another implementation's containers.
        let auto: &[(&str, &[&[usize]])] = &[
            ("c,bac,b->", &[&[3], &[5, 3, 3], &[5]]),
            ("igdf,dih,id->", &[&[9, 9, 9, 2], &[9, 9, 9], &[9, 9]]),
            ("fg,hf,ceab", &[&[8, 8], &[8, 8], &[8, 8, 8, 8]]),
            ("bd,bee,cdea->dbe", &[&[11, 11], &[11, 3, 3], &[5, 11, 3, 5]]),
            ("f,bdcf,ef,debc->cde", &[&[5], &[2, 4, 5, 5], &[3, 5], &[4, 3, 2, 5]]),
            ("fcg,b,chda,d->gc", &[&[64, 64, 2], &[2], &[64, 64, 2, 9], &[2]]),
            ("f,a,cad,baf", &[&[8], &[8], &[8, 8, 8], &[8, 8, 8]]),
            ("cabd,acd,e,bea->aec", &[&[3, 11, 5, 300], &[11, 3, 300], &[2], &[5, 2, 11]]),
            ("ca,cde,b,c,dcb->de", &[&[5, 4], &[5, 4, 3], &[5], &[5], &[4, 5, 5]]),
            ("df,abec,df,e,e->bc", &[&[9, 64], &[2, 9, 2, 2], &[9, 64], &[2], &[2]]),
            ("acb,a,bac,bca,ac", &[&[8, 8, 8], &[8], &[8, 8, 8], &[8, 8, 8], &[8, 8]]),
            ("cb,b,bc,aac,aa->bac", &[&[3, 2], &[2], &[2, 3], &[3, 3, 3], &[3, 3]]),
            (
                "gcae,ca,adgf,d,cegb,becg->f",
                &[&[4, 5, 3, 5], &[5, 3], &[3, 4, 4, 4], &[4], &[5, 5, 4, 4], &[4, 5, 5, 4]],
            ),
            ("gfh,dage,bc,gbae,a,fca->", &[&[2, 9, 2], &[64, 2, 2, 9], &[64, 64], &[2, 64, 2, 9], &[2], &[9, 64, 2]]),
            ("gf,egih,cadb,d,haf,cbgf", &[&[8, 8], &[8, 8, 8, 8], &[8, 8, 8, 8], &[8], &[8, 8, 8], &[8, 8, 8, 8]]),
            (
                "bcca,c,abc,aab,cc,bac->cb",
                &[&[5, 300, 300, 7], &[300], &[7, 5, 300], &[7, 7, 5], &[300, 300], &[5, 7, 300]],
            ),
            ("ca,b,ac,c,c,a,cba->ba", &[&[4, 2], &[5], &[2, 4], &[4], &[4], &[2], &[4, 5, 2]]),
            (
                "adbc,acd,bca,c,bdca,cb,dacb->dcb",
                &[&[9, 64, 2, 9], &[9, 9, 64], &[2, 9, 9], &[9], &[2, 64, 9, 9], &[9, 2], &[64, 9, 9, 2]],
            ),
            (
                "dac,bcde,ecda,ed,a,cbed,daeb",
                &[&[8, 8, 8], &[8, 8, 8, 8], &[8, 8, 8, 8], &[8, 8], &[8], &[8, 8, 8, 8], &[8, 8, 8, 8]],
            ),
            (
                "adbe,ecd,aa,edc,db,dca,eab->b",
                &[&[2, 300, 300, 5], &[5, 7, 300], &[2, 2], &[5, 300, 7], &[300, 300], &[300, 7, 2], &[5, 2, 300]],
            ),
            (
                "ecda,e,edc,c,ch,g,hgf,ea->",
                &[&[5, 5, 3, 4], &[5], &[5, 3, 5], &[5], &[5, 5], &[5], &[5, 5, 4], &[5, 4]],
            ),
            (
                "cab,bca,c,b,acb,ab,bc,b->bca",
                &[&[64, 2, 9], &[9, 64, 2], &[64], &[9], &[2, 64, 9], &[2, 9], &[9, 64], &[9]],
            ),
            ("hd,c,id,igf,fhb,bc,afi,e", &[&[8, 8], &[8], &[8, 8], &[8, 8, 8], &[8, 8, 8], &[8, 8], &[8, 8, 8], &[8]]),
            (
                "bbca,acb,bb,aab,bacc,ba,ca,cc->c",
                &[&[7, 7, 3, 3], &[3, 3, 7], &[7, 7], &[3, 3, 7], &[7, 3, 3, 3], &[7, 3], &[3, 3], &[3, 3]],
            ),
            (
                "cdab,ac,bdca,ca,dcba,a,abdc,bad,b->d",
                &[&[4, 5, 3, 4], &[3, 4], &[4, 5, 4, 3], &[4, 3], &[5, 4, 4, 3], &[3], &[3, 4, 5, 4], &[4, 3, 5], &[4]],
            ),
            (
                "h,ghe,c,dbif,gicd,ice,dgh,c,bch->e",
                &[&[2], &[2, 2, 9], &[64], &[9, 2, 9, 9], &[2, 9, 64, 9], &[9, 64, 9], &[9, 2, 2], &[64], &[2, 64, 2]],
            ),
            (
                "gdf,eabg,c,d,gc,dcb,e,db,abfc",
                &[&[8, 8, 8], &[8, 8, 8, 8], &[8], &[8], &[8, 8], &[8, 8, 8], &[8], &[8, 8], &[8, 8, 8, 8]],
            ),
            (
                "bb,abdc,abadc,cdba,addc,ba,abdd,cc,dc->",
                &[
                    &[3, 3],
                    &[5, 3, 3, 300],
                    &[5, 3, 5, 3, 300],
                    &[300, 3, 3, 5],
                    &[5, 3, 3, 300],
                    &[3, 5],
                    &[5, 3, 3, 3],
                    &[300, 300],
                    &[3, 300],
                ],
            ),
            (
                "abd,adbc,ea,de,fdbe,c,e,afdc,ed,c->fd",
                &[&[2, 3, 4], &[2, 4, 3, 3], &[3, 2], &[4, 3], &[5, 4, 3, 3], &[3], &[3], &[2, 5, 4, 3], &[3, 4], &[3]],
            ),
            (
                "b,bdac,bc,ab,cd,d,db,cd,bac,bacd->a",
                &[&[2], &[2, 9, 2, 2], &[2, 2], &[2, 2], &[2, 9], &[9], &[9, 2], &[2, 9], &[2, 2, 2], &[2, 2, 2, 9]],
            ),
            (
                "bca,a,bca,acb,acb,abc,ca,cab,bc,c",
                &[&[8, 8, 8], &[8], &[8, 8, 8], &[8, 8, 8], &[8, 8, 8], &[8, 8, 8], &[8, 8], &[8, 8, 8], &[8, 8], &[8]],
            ),
            (
                "dd,c,bbde,ebda,cda,edc,ad,caeb,aadb,cee->e",
                &[
                    &[7, 7],
                    &[11],
                    &[11, 11, 7, 3],
                    &[3, 11, 7, 11],
                    &[11, 7, 11],
                    &[3, 7, 11],
                    &[11, 7],
                    &[11, 11, 3, 11],
                    &[11, 11, 7, 11],
                    &[11, 3, 3],
                ],
            ),
            (
                "bca,bc,cb,ac,c,b,b,ac,c,bac,ac->cb",
                &[&[3, 3, 2], &[3, 3], &[3, 3], &[2, 3], &[3], &[3], &[3], &[2, 3], &[3], &[3, 2, 3], &[2, 3]],
            ),
            (
                "g,cbge,bd,f,d,agd,gbe,f,agd,daec,bag->gc",
                &[
                    &[64],
                    &[64, 9, 64, 9],
                    &[9, 9],
                    &[9],
                    &[9],
                    &[64, 64, 9],
                    &[64, 9, 9],
                    &[9],
                    &[64, 64, 9],
                    &[9, 64, 9, 64],
                    &[9, 64, 64],
                ],
            ),
            (
                "cd,c,ad,cbha,cha,gea,fec,hce,abfd,gdbe,dfgb",
                &[
                    &[8, 8],
                    &[8],
                    &[8, 8],
                    &[8, 8, 8, 8],
                    &[8, 8, 8],
                    &[8, 8, 8],
                    &[8, 8, 8],
                    &[8, 8, 8],
                    &[8, 8, 8, 8],
                    &[8, 8, 8, 8],
                    &[8, 8, 8, 8],
                ],
            ),
            (
                "gaac,a,edg,ahbf,ddea,hcg,hcef,ff,h,fh,gc->bc",
                &[
                    &[3, 11, 11, 2],
                    &[11],
                    &[5, 11, 3],
                    &[11, 7, 5, 2],
                    &[11, 11, 5, 11],
                    &[7, 2, 3],
                    &[7, 2, 5, 2],
                    &[2, 2],
                    &[7],
                    &[2, 7],
                    &[3, 2],
                ],
            ),
            (
                "d,cdbe,d,baec,ab,e,aeb,acd,ac,e,a,cea->adc",
                &[
                    &[3],
                    &[3, 3, 4, 2],
                    &[3],
                    &[4, 5, 2, 3],
                    &[5, 4],
                    &[2],
                    &[5, 2, 4],
                    &[5, 3, 3],
                    &[5, 3],
                    &[2],
                    &[5],
                    &[3, 2, 5],
                ],
            ),
            (
                "fecb,fe,ebf,d,cd,ab,f,f,bdf,faed,cb,dbf->fab",
                &[
                    &[9, 64, 2, 9],
                    &[9, 64],
                    &[64, 9, 9],
                    &[64],
                    &[2, 64],
                    &[9, 9],
                    &[9],
                    &[9],
                    &[9, 64, 9],
                    &[9, 9, 64, 64],
                    &[2, 9],
                    &[64, 9, 9],
                ],
            ),
            (
                "ade,abd,f,b,bdg,bcfg,degb,fcbe,cef,afg,bad,da",
                &[
                    &[8, 8, 8],
                    &[8, 8, 8],
                    &[8],
                    &[8],
                    &[8, 8, 8],
                    &[8, 8, 8, 8],
                    &[8, 8, 8, 8],
                    &[8, 8, 8, 8],
                    &[8, 8, 8],
                    &[8, 8, 8],
                    &[8, 8, 8],
                    &[8, 8],
                ],
            ),
            (
                "c,dabc,daac,c,ac,dab,dac,dd,cad,bc,cbdd,adac->c",
                &[
                    &[7],
                    &[300, 2, 11, 7],
                    &[300, 2, 2, 7],
                    &[7],
                    &[2, 7],
                    &[300, 2, 11],
                    &[300, 2, 7],
                    &[300, 300],
                    &[7, 2, 300],
                    &[11, 7],
                    &[7, 11, 300, 300],
                    &[2, 300, 2, 7],
                ],
            ),
            (
                "acdb,fb,cde,e,fced,eda,eaf,c,fc,dafc,aecf,af,fc->bda",
                &[
                    &[3, 5, 5, 3],
                    &[4, 3],
                    &[5, 5, 5],
                    &[5],
                    &[4, 5, 5, 5],
                    &[5, 5, 3],
                    &[5, 3, 4],
                    &[5],
                    &[4, 5],
                    &[5, 3, 4, 5],
                    &[3, 5, 5, 4],
                    &[3, 4],
                    &[4, 5],
                ],
            ),
            (
                "d,bdg,ca,afg,c,gef,c,fa,gea,gad,gdce,ab,c->cf",
                &[
                    &[2],
                    &[64, 2, 64],
                    &[64, 64],
                    &[64, 2, 64],
                    &[64],
                    &[64, 64, 2],
                    &[64],
                    &[2, 64],
                    &[64, 64, 64],
                    &[64, 64, 2],
                    &[64, 2, 64, 64],
                    &[64, 64],
                    &[64],
                ],
            ),
            (
                "dcai,cb,bgc,hd,h,h,ch,degc,a,ci,ai,hai,hc",
                &[
                    &[8, 8, 8, 8],
                    &[8, 8],
                    &[8, 8, 8],
                    &[8, 8],
                    &[8],
                    &[8],
                    &[8, 8],
                    &[8, 8, 8, 8],
                    &[8],
                    &[8, 8],
                    &[8, 8],
                    &[8, 8, 8],
                    &[8, 8],
                ],
            ),
            (
                "ceb,eba,bb,abeed,dabe,aeb,bcd,beac,ebb,eda,acb,abcda,bbde->",
                &[
                    &[300, 11, 300],
                    &[11, 300, 5],
                    &[300, 300],
                    &[5, 300, 11, 11, 300],
                    &[300, 5, 300, 11],
                    &[5, 11, 300],
                    &[300, 300, 300],
                    &[300, 11, 5, 300],
                    &[11, 300, 300],
                    &[11, 300, 5],
                    &[5, 300, 300],
                    &[5, 300, 300, 300, 5],
                    &[300, 300, 300, 11],
                ],
            ),
            (
                "ba,cb,a,ac,cab,cab,c,cba,bca,a,a,a,cba,c->",
                &[
                    &[3, 2],
                    &[3, 3],
                    &[2],
                    &[2, 3],
                    &[3, 2, 3],
                    &[3, 2, 3],
                    &[3],
                    &[3, 3, 2],
                    &[3, 3, 2],
                    &[2],
                    &[2],
                    &[2],
                    &[3, 3, 2],
                    &[3],
                ],
            ),
            (
                "edcb,bdce,b,bad,ce,d,dabe,ceb,dbea,c,eba,ce,ad,edb->",
                &[
                    &[9, 64, 9, 9],
                    &[9, 64, 9, 9],
                    &[9],
                    &[9, 2, 64],
                    &[9, 9],
                    &[64],
                    &[64, 2, 9, 9],
                    &[9, 9, 9],
                    &[64, 9, 9, 2],
                    &[9],
                    &[9, 9, 2],
                    &[9, 9],
                    &[2, 64],
                    &[9, 64, 9],
                ],
            ),
            (
                "abec,bac,dc,be,abce,bedc,cbed,debc,ad,acde,dba,ecd,ed,cab",
                &[
                    &[8, 8, 8, 8],
                    &[8, 8, 8],
                    &[8, 8],
                    &[8, 8],
                    &[8, 8, 8, 8],
                    &[8, 8, 8, 8],
                    &[8, 8, 8, 8],
                    &[8, 8, 8, 8],
                    &[8, 8],
                    &[8, 8, 8, 8],
                    &[8, 8, 8],
                    &[8, 8, 8],
                    &[8, 8],
                    &[8, 8, 8],
                ],
            ),
            (
                "ac,acb,aac,a,bbca,ab,c,b,b,b,abc,cab,aca,ba->ba",
                &[
                    &[7, 300],
                    &[7, 300, 11],
                    &[7, 7, 300],
                    &[7],
                    &[11, 11, 300, 7],
                    &[7, 11],
                    &[300],
                    &[11],
                    &[11],
                    &[11],
                    &[7, 11, 300],
                    &[300, 7, 11],
                    &[7, 300, 7],
                    &[11, 7],
                ],
            ),
            (
                "bag,gd,gcb,fbec,adg,a,edca,e,bcdg,cedg,bde,db,f,dbe,ea->gef",
                &[
                    &[2, 5, 5],
                    &[5, 5],
                    &[5, 4, 2],
                    &[4, 2, 5, 4],
                    &[5, 5, 5],
                    &[5],
                    &[5, 5, 4, 5],
                    &[5],
                    &[2, 4, 5, 5],
                    &[4, 5, 5, 5],
                    &[2, 5, 5],
                    &[5, 2],
                    &[4],
                    &[5, 2, 5],
                    &[5, 5],
                ],
            ),
            (
                "ibe,hbeg,hfgb,gi,ahg,g,dgb,gdi,f,fgd,dhaf,dh,hfd,ghcd,g->",
                &[
                    &[2, 9, 64],
                    &[2, 9, 64, 64],
                    &[2, 64, 64, 9],
                    &[64, 2],
                    &[2, 2, 64],
                    &[64],
                    &[9, 64, 9],
                    &[64, 9, 2],
                    &[64],
                    &[64, 64, 9],
                    &[9, 2, 2, 64],
                    &[9, 2],
                    &[2, 64, 9],
                    &[64, 2, 2, 9],
                    &[64],
                ],
            ),
            (
                "gea,d,a,c,dea,f,dcga,ge,fcea,fged,c,cef,geab,aedg,cb",
                &[
                    &[8, 8, 8],
                    &[8],
                    &[8],
                    &[8],
                    &[8, 8, 8],
                    &[8],
                    &[8, 8, 8, 8],
                    &[8, 8],
                    &[8, 8, 8, 8],
                    &[8, 8, 8, 8],
                    &[8],
                    &[8, 8, 8],
                    &[8, 8, 8, 8],
                    &[8, 8, 8, 8],
                    &[8, 8],
                ],
            ),
            (
                "cbd,bacae,ce,dde,c,cde,a,dba,dbec,aed,eebc,c,d,bde,eb->",
                &[
                    &[3, 7, 5],
                    &[7, 11, 3, 11, 3],
                    &[3, 3],
                    &[5, 5, 3],
                    &[3],
                    &[3, 5, 3],
                    &[11],
                    &[5, 7, 11],
                    &[5, 7, 3, 3],
                    &[11, 3, 5],
                    &[3, 3, 7, 3],
                    &[3],
                    &[5],
                    &[7, 5, 3],
                    &[3, 7],
                ],
            ),
            (
                "b,edg,a,f,e,ba,bcea,abfe,cgb,a,d,fed,ea,bcde,c,cg->",
                &[
                    &[4],
                    &[5, 2, 4],
                    &[4],
                    &[4],
                    &[5],
                    &[4, 4],
                    &[4, 3, 5, 4],
                    &[4, 4, 4, 5],
                    &[3, 4, 4],
                    &[4],
                    &[2],
                    &[4, 5, 2],
                    &[5, 4],
                    &[4, 3, 2, 5],
                    &[3],
                    &[3, 4],
                ],
            ),
            (
                "gbf,geb,h,d,ceia,fib,ehfg,ec,bedi,hi,a,dhgb,aife,d,i,hif->hd",
                &[
                    &[2, 9, 9],
                    &[2, 9, 9],
                    &[9],
                    &[64],
                    &[2, 9, 9, 64],
                    &[9, 9, 9],
                    &[9, 9, 9, 2],
                    &[9, 2],
                    &[9, 9, 64, 9],
                    &[9, 9],
                    &[64],
                    &[64, 9, 2, 9],
                    &[64, 9, 9, 9],
                    &[64],
                    &[9],
                    &[9, 9, 9],
                ],
            ),
            (
                "ebca,dacb,acd,ec,cdeb,d,e,be,eacb,cda,ebdc,ce,bead,eadc,eb,dcae",
                &[
                    &[8, 8, 8, 8],
                    &[8, 8, 8, 8],
                    &[8, 8, 8],
                    &[8, 8],
                    &[8, 8, 8, 8],
                    &[8],
                    &[8],
                    &[8, 8],
                    &[8, 8, 8, 8],
                    &[8, 8, 8],
                    &[8, 8, 8, 8],
                    &[8, 8],
                    &[8, 8, 8, 8],
                    &[8, 8, 8, 8],
                    &[8, 8],
                    &[8, 8, 8, 8],
                ],
            ),
            (
                "hbd,h,e,bc,febc,dbc,ff,dd,ec,f,bga,bec,ff,aa,fbfd,dbg->bg",
                &[
                    &[7, 300, 11],
                    &[7],
                    &[2],
                    &[300, 3],
                    &[300, 2, 300, 3],
                    &[11, 300, 3],
                    &[300, 300],
                    &[11, 11],
                    &[2, 3],
                    &[300],
                    &[300, 300, 11],
                    &[300, 2, 3],
                    &[300, 300],
                    &[11, 11],
                    &[300, 300, 300, 11],
                    &[11, 300, 300],
                ],
            ),
            (
                "bg,b,e,dfg,gecf,ag,acg,gh,gdef,gf,gafc,hed,bcg,fdg,fh,h,bhgc->",
                &[
                    &[3, 3],
                    &[3],
                    &[2],
                    &[4, 3, 3],
                    &[3, 2, 3, 3],
                    &[2, 3],
                    &[2, 3, 3],
                    &[3, 4],
                    &[3, 4, 2, 3],
                    &[3, 3],
                    &[3, 2, 3, 3],
                    &[4, 2, 4],
                    &[3, 3, 3],
                    &[3, 4, 3],
                    &[3, 4],
                    &[4],
                    &[3, 4, 3, 3],
                ],
            ),
            (
                "abcf,dba,f,acfd,acb,dfc,df,ecda,caf,cbd,dcaf,ed,fdae,edfb,b,ca,dc->ead",
                &[
                    &[64, 64, 64, 9],
                    &[9, 64, 64],
                    &[9],
                    &[64, 64, 9, 9],
                    &[64, 64, 64],
                    &[9, 9, 64],
                    &[9, 9],
                    &[9, 64, 9, 64],
                    &[64, 64, 9],
                    &[64, 64, 9],
                    &[9, 64, 64, 9],
                    &[9, 9],
                    &[9, 9, 64, 9],
                    &[9, 9, 9, 64],
                    &[64],
                    &[64, 64],
                    &[9, 64],
                ],
            ),
            (
                "cb,cba,bca,b,c,c,bac,cab,abc,cab,ab,abc,cab,cab,ca,bc,ac",
                &[
                    &[8, 8],
                    &[8, 8, 8],
                    &[8, 8, 8],
                    &[8],
                    &[8],
                    &[8],
                    &[8, 8, 8],
                    &[8, 8, 8],
                    &[8, 8, 8],
                    &[8, 8, 8],
                    &[8, 8],
                    &[8, 8, 8],
                    &[8, 8, 8],
                    &[8, 8, 8],
                    &[8, 8],
                    &[8, 8],
                    &[8, 8],
                ],
            ),
            (
                "a,h,aih,h,chbf,bdg,gfigb,if,gei,g,igbc,c,g,fbc,aa,g,cegfe->fe",
                &[
                    &[2],
                    &[5],
                    &[2, 11, 5],
                    &[5],
                    &[7, 5, 2, 300],
                    &[2, 2, 2],
                    &[2, 300, 11, 2, 2],
                    &[11, 300],
                    &[2, 300, 11],
                    &[2],
                    &[11, 2, 2, 7],
                    &[7],
                    &[2],
                    &[300, 2, 7],
                    &[2, 2],
                    &[2],
                    &[7, 300, 2, 300, 300],
                ],
            ),
            (
                "gc,ebaf,ef,bcdf,dh,ceba,c,eafd,egf,eghf,e,aehb,bhe,bfhe,fbd,c,gb,fe->",
                &[
                    &[2, 4],
                    &[2, 5, 5, 4],
                    &[2, 4],
                    &[5, 4, 2, 4],
                    &[2, 3],
                    &[4, 2, 5, 5],
                    &[4],
                    &[2, 5, 4, 2],
                    &[2, 2, 4],
                    &[2, 2, 3, 4],
                    &[2],
                    &[5, 2, 3, 5],
                    &[5, 3, 2],
                    &[5, 4, 3, 2],
                    &[4, 5, 2],
                    &[4],
                    &[2, 5],
                    &[4, 2],
                ],
            ),
            (
                "ed,bdec,cad,bade,ae,cad,bc,dca,cbde,dbea,eacd,ab,d,c,ebc,bdac,bcea,c->",
                &[
                    &[2, 9],
                    &[2, 9, 2, 64],
                    &[64, 9, 9],
                    &[2, 9, 9, 2],
                    &[9, 2],
                    &[64, 9, 9],
                    &[2, 64],
                    &[9, 64, 9],
                    &[64, 2, 9, 2],
                    &[9, 2, 2, 9],
                    &[2, 9, 64, 9],
                    &[9, 2],
                    &[9],
                    &[64],
                    &[2, 2, 64],
                    &[2, 9, 9, 64],
                    &[2, 64, 2, 9],
                    &[64],
                ],
            ),
            (
                "edfa,ac,cfba,badf,ebaf,abef,afbe,abdf,af,fadb,afbe,aecb,a,d,fdcb,bfac,de,adcf",
                &[
                    &[8, 8, 8, 8],
                    &[8, 8],
                    &[8, 8, 8, 8],
                    &[8, 8, 8, 8],
                    &[8, 8, 8, 8],
                    &[8, 8, 8, 8],
                    &[8, 8, 8, 8],
                    &[8, 8, 8, 8],
                    &[8, 8],
                    &[8, 8, 8, 8],
                    &[8, 8, 8, 8],
                    &[8, 8, 8, 8],
                    &[8],
                    &[8],
                    &[8, 8, 8, 8],
                    &[8, 8, 8, 8],
                    &[8, 8],
                    &[8, 8, 8, 8],
                ],
            ),
            (
                "dcb,bdcaa,bb,bdac,cdd,ba,d,bdac,bcdab,cd,d,a,aadcb,dbc,a,c,dcab,b->adb",
                &[
                    &[300, 300, 5],
                    &[5, 300, 300, 5, 5],
                    &[5, 5],
                    &[5, 300, 5, 300],
                    &[300, 300, 300],
                    &[5, 5],
                    &[300],
                    &[5, 300, 5, 300],
                    &[5, 300, 300, 5, 5],
                    &[300, 300],
                    &[300],
                    &[5],
                    &[5, 5, 300, 300, 5],
                    &[300, 5, 300],
                    &[5],
                    &[300],
                    &[300, 300, 5, 5],
                    &[5],
                ],
            ),
        ];
        let auto_high_quality: &[(&str, &[&[usize]])] = &[
            ("a,cab,c->b", &[&[4], &[4, 4, 3], &[4]]),
            ("abc,c,b->cba", &[&[64, 9, 2], &[2], &[9]]),
            ("bdag,dgc,edb,ecf->bc", &[&[2, 5, 3, 3], &[5, 3, 2], &[4, 5, 2], &[4, 2, 5]]),
            ("c,eb,ea,abed->eac", &[&[2], &[64, 9], &[64, 64], &[64, 9, 64, 64]]),
            ("gc,bdfe,afd,gf,df->", &[&[2, 5], &[4, 3, 5, 2], &[4, 5, 3], &[2, 5], &[3, 5]]),
            ("bec,ebca,ca,bd,ecda->", &[&[9, 9, 9], &[9, 9, 9, 64], &[9, 64], &[9, 64], &[9, 9, 64, 64]]),
            ("gad,deb,a,cdbf,ae,agbd->dc", &[&[2, 5, 2], &[2, 4, 4], &[5], &[2, 2, 4, 2], &[5, 4], &[5, 2, 4, 2]]),
            ("afbc,e,ead,ed,cfd,d->cf", &[&[2, 64, 9, 2], &[9], &[9, 2, 64], &[9, 64], &[2, 64, 64], &[64]]),
            (
                "hfcg,bch,acfg,c,gbce,gad,f->a",
                &[&[2, 4, 4, 2], &[3, 4, 2], &[5, 4, 4, 2], &[4], &[2, 3, 4, 3], &[2, 5, 5], &[4]],
            ),
            ("a,bca,ab,bca,ca,ab,b->bc", &[&[2], &[64, 64, 2], &[2, 64], &[64, 64, 2], &[64, 2], &[2, 64], &[64]]),
            (
                "da,cba,cab,ba,ca,dbac,bd,da->cda",
                &[&[2, 2], &[2, 3, 2], &[2, 2, 3], &[3, 2], &[2, 2], &[2, 3, 2, 2], &[3, 2], &[2, 2]],
            ),
            ("f,ce,ce,d,adce,ceba,d,c->", &[&[64], &[9, 9], &[9, 9], &[2], &[9, 2, 9, 9], &[9, 9, 64, 9], &[2], &[9]]),
            (
                "c,bg,dea,edbg,be,fae,fabe,ecfa,a->",
                &[&[3], &[2, 2], &[3, 3, 3], &[3, 3, 2, 2], &[2, 3], &[2, 3, 3], &[2, 3, 2, 3], &[3, 3, 2, 3], &[3]],
            ),
            (
                "g,h,dbag,a,d,adc,efh,eghc,g->bd",
                &[&[9], &[64], &[64, 2, 2, 9], &[2], &[64], &[2, 64, 9], &[64, 2, 64], &[64, 9, 64, 9], &[9]],
            ),
            (
                "ge,ac,abfe,iab,hg,fdgi,fa,i,hid,igdc->",
                &[
                    &[4, 4],
                    &[5, 2],
                    &[5, 4, 2, 4],
                    &[3, 5, 4],
                    &[2, 4],
                    &[2, 5, 4, 3],
                    &[2, 5],
                    &[3],
                    &[2, 3, 5],
                    &[3, 4, 5, 2],
                ],
            ),
            (
                "bc,cba,a,a,cb,ca,b,a,ac,abc->cab",
                &[&[9, 64], &[64, 9, 2], &[2], &[2], &[64, 9], &[64, 2], &[9], &[2], &[2, 64], &[2, 9, 64]],
            ),
            (
                "dgb,af,bef,ce,adfc,dc,ag,c,fag,ad,g->",
                &[
                    &[3, 5, 3],
                    &[3, 2],
                    &[3, 2, 2],
                    &[5, 2],
                    &[3, 3, 2, 5],
                    &[3, 5],
                    &[3, 5],
                    &[5],
                    &[2, 3, 5],
                    &[3, 3],
                    &[5],
                ],
            ),
            (
                "b,b,c,b,b,a,acb,cb,bca,bca,a->cb",
                &[&[9], &[9], &[64], &[9], &[9], &[2], &[2, 64, 9], &[64, 9], &[9, 64, 2], &[9, 64, 2], &[2]],
            ),
            (
                "abcd,ad,d,bad,cabd,c,ba,dc,bd,dac,d,a->",
                &[
                    &[2, 5, 2, 5],
                    &[2, 5],
                    &[5],
                    &[5, 2, 5],
                    &[2, 2, 5, 5],
                    &[2],
                    &[5, 2],
                    &[5, 2],
                    &[5, 5],
                    &[5, 2, 2],
                    &[5],
                    &[2],
                ],
            ),
            (
                "e,ch,ge,dahf,gicf,i,af,ai,d,gi,dhf,a->e",
                &[
                    &[9],
                    &[9, 2],
                    &[2, 9],
                    &[9, 64, 2, 64],
                    &[2, 9, 9, 64],
                    &[9],
                    &[64, 64],
                    &[64, 9],
                    &[9],
                    &[2, 9],
                    &[9, 2, 64],
                    &[64],
                ],
            ),
        ];
        let optimal: &[(&str, &[&[usize]])] = &[
            ("bda,cadb,dbc->adb", &[&[4, 10, 10], &[3, 10, 10, 4], &[10, 4, 3]]),
            ("bg,fgb,ecbg->gcf", &[&[2, 3], &[2, 3, 2], &[10, 2, 2, 3]]),
            ("bf,dgcb,gbaf->bf", &[&[10, 2], &[2, 3, 10, 10], &[3, 10, 10, 2]]),
            ("a,a,dbac,dac->", &[&[2], &[2], &[10, 10, 2, 2], &[10, 2, 2]]),
            ("b,c,c,bc->b", &[&[2], &[2], &[2], &[2, 2]]),
            ("be,bdc,de,dc->", &[&[4, 2], &[4, 10, 10], &[10, 2], &[10, 10]]),
            ("cb,a,b,b,b->c", &[&[3, 4], &[10], &[4], &[4], &[4]]),
            ("cba,ac,ca,abc,a->b", &[&[3, 4, 10], &[10, 3], &[3, 10], &[10, 4, 3], &[10]]),
            ("de,c,b,ad,dbce->bda", &[&[3, 2], &[2], &[4], &[3, 3], &[3, 4, 2, 2]]),
            ("df,afcb,fe,fb,efd,ad->", &[&[3, 4], &[4, 4, 4, 3], &[4, 4], &[4, 3], &[4, 4, 3], &[4, 3]]),
            ("aed,bade,ea,b,be,cead->b", &[&[10, 3, 4], &[10, 10, 4, 3], &[3, 10], &[10], &[10, 3], &[3, 3, 10, 4]]),
            (
                "abcd,cd,bdca,abdc,dcba,cbd->b",
                &[&[10, 3, 4, 2], &[4, 2], &[3, 2, 4, 10], &[10, 3, 2, 4], &[2, 4, 3, 10], &[4, 3, 2]],
            ),
            (
                "ba,cbd,b,a,da,cdb,acbd->",
                &[&[10, 10], &[10, 10, 10], &[10], &[10], &[10, 10], &[10, 10, 10], &[10, 10, 10, 10]],
            ),
            (
                "adbc,abde,bad,ecb,ecb,be,cdbe->cd",
                &[&[3, 4, 3, 10], &[3, 3, 4, 2], &[3, 3, 4], &[2, 10, 3], &[2, 10, 3], &[3, 2], &[10, 4, 3, 2]],
            ),
            ("abc,ac,bc,bca,b,b,cba->abc", &[&[2, 3, 3], &[2, 3], &[3, 3], &[3, 3, 2], &[3], &[3], &[3, 3, 2]]),
        ];
        let dynamic_programming: &[(&str, &[&[usize]])] = &[
            ("d,cb,badc->c", &[&[5], &[2, 3], &[3, 3, 5, 2]]),
            ("cd,bac,acdb->ac", &[&[9, 9], &[64, 9, 9], &[9, 9, 9, 64]]),
            ("a,abcd,b", &[&[8], &[8, 8, 8, 8], &[8]]),
            ("aicc,cfc,ifa->", &[&[7, 5, 5, 5], &[5, 11, 5], &[5, 11, 7]]),
            ("bgad,cbgf,gad,e->", &[&[5, 3, 3, 2], &[2, 5, 3, 3], &[3, 3, 2], &[2]]),
            ("de,dae,edab,ae->d", &[&[9, 9], &[9, 64, 9], &[9, 9, 64, 2], &[64, 9]]),
            ("afeb,egad,bdc,ab", &[&[8, 8, 8, 8], &[8, 8, 8, 8], &[8, 8, 8], &[8, 8]]),
            ("fbf,ha,hceb,faih->ca", &[&[3, 5, 3], &[5, 300], &[5, 11, 3, 5], &[3, 300, 7, 5]]),
            ("c,cba,ba,cba,acb->a", &[&[2], &[2, 2, 4], &[2, 4], &[2, 2, 4], &[4, 2, 2]]),
            ("b,ec,b,bd,eadb->dbe", &[&[2], &[9, 2], &[2], &[2, 64], &[9, 2, 64, 2]]),
            ("hde,bcg,hg,gb,bea", &[&[8, 8, 8], &[8, 8, 8], &[8, 8], &[8, 8], &[8, 8, 8]]),
            ("cc,f,fe,ch,h->", &[&[300, 300], &[300], &[300, 5], &[300, 2], &[2]]),
            ("gf,d,b,db,d,cf->f", &[&[4, 2], &[2], &[3], &[2, 3], &[2], &[5, 2]]),
            ("b,bca,bca,c,c,acb->cab", &[&[2], &[2, 2, 9], &[2, 2, 9], &[2], &[2], &[9, 2, 2]]),
            ("dac,cdba,ac,bc,d,ac", &[&[8, 8, 8], &[8, 8, 8, 8], &[8, 8], &[8, 8], &[8], &[8, 8]]),
            ("ecga,bdaf,ge,bc,ca,ec->adg", &[&[2, 5, 300, 2], &[300, 5, 2, 5], &[300, 2], &[300, 5], &[5, 2], &[2, 5]]),
            (
                "abhg,fhge,bdh,ce,hd,hecd,a->f",
                &[&[3, 3, 5, 3], &[4, 5, 3, 5], &[3, 3, 5], &[5, 5], &[5, 3], &[5, 5, 5, 3], &[3]],
            ),
            ("g,edf,ba,g,gaeh,hbg,be->g", &[&[9], &[2, 2, 64], &[64, 2], &[9], &[9, 2, 2, 2], &[2, 64, 9], &[64, 2]]),
            (
                "che,bcd,hc,ceai,icgf,d,fbia",
                &[&[8, 8, 8], &[8, 8, 8], &[8, 8], &[8, 8, 8, 8], &[8, 8, 8, 8], &[8], &[8, 8, 8, 8]],
            ),
            (
                "dbadc,dcb,aa,abc,d,bacd,dbab->dba",
                &[&[11, 2, 2, 11, 3], &[11, 3, 2], &[2, 2], &[2, 2, 3], &[11], &[2, 2, 3, 11], &[11, 2, 2, 2]],
            ),
            (
                "he,gfc,b,b,e,bfe,dahe,fbe->d",
                &[&[5, 5], &[2, 2, 2], &[2], &[2], &[5], &[2, 2, 5], &[3, 4, 5, 5], &[2, 2, 5]],
            ),
            (
                "ca,cba,c,bc,ab,cba,c,bc->",
                &[&[64, 9], &[64, 2, 9], &[64], &[2, 64], &[9, 2], &[64, 2, 9], &[64], &[2, 64]],
            ),
            ("c,bac,c,cb,b,bac,bc,ab", &[&[8], &[8, 8, 8], &[8], &[8, 8], &[8], &[8, 8, 8], &[8, 8], &[8, 8]]),
            (
                "ba,ab,bcad,bacd,b,dbe,adb,ee->",
                &[&[2, 2], &[2, 2], &[2, 7, 2, 300], &[2, 2, 7, 300], &[2], &[300, 2, 2], &[2, 300, 2], &[2, 2]],
            ),
            (
                "cab,bac,c,a,cab,b,abc,bc,bca->a",
                &[&[2, 4, 3], &[3, 4, 2], &[2], &[4], &[2, 4, 3], &[3], &[4, 3, 2], &[3, 2], &[3, 2, 4]],
            ),
            (
                "gfd,dcfg,dfbc,begc,gb,bcfd,ac,abed,f->age",
                &[
                    &[2, 2, 9],
                    &[9, 9, 2, 2],
                    &[9, 2, 2, 9],
                    &[2, 2, 2, 9],
                    &[2, 2],
                    &[2, 9, 2, 9],
                    &[9, 9],
                    &[9, 2, 2, 9],
                    &[2],
                ],
            ),
            ("c,d,a,bd,da,ad,adbc,cd,d", &[&[8], &[8], &[8], &[8, 8], &[8, 8], &[8, 8], &[8, 8, 8, 8], &[8, 8], &[8]]),
            (
                "bc,b,cba,cabc,ac,c,a,acb,b->cba",
                &[&[11, 3], &[11], &[3, 11, 3], &[3, 3, 11, 3], &[3, 3], &[3], &[3], &[3, 3, 11], &[11]],
            ),
            (
                "ecd,g,dbeh,if,ei,dfie,gc,a,b,ci->ahd",
                &[&[2, 3, 2], &[5], &[2, 2, 2, 5], &[2, 5], &[2, 2], &[2, 5, 2, 2], &[5, 3], &[4], &[2], &[3, 2]],
            ),
            (
                "bca,bac,bc,ac,bc,a,ac,c,cb,bac->c",
                &[&[9, 2, 2], &[9, 2, 2], &[9, 2], &[2, 2], &[9, 2], &[2], &[2, 2], &[2], &[2, 9], &[9, 2, 2]],
            ),
            (
                "dicf,cgei,gi,c,fb,bdia,afc,iea,cgda,fei",
                &[
                    &[8, 8, 8, 8],
                    &[8, 8, 8, 8],
                    &[8, 8],
                    &[8],
                    &[8, 8],
                    &[8, 8, 8, 8],
                    &[8, 8, 8],
                    &[8, 8, 8],
                    &[8, 8, 8, 8],
                    &[8, 8, 8],
                ],
            ),
            (
                "d,bc,dc,ca,ad,acdba,bc,d,dba,cdba->ad",
                &[&[5], &[7, 3], &[5, 3], &[3, 7], &[7, 5], &[7, 3, 5, 7, 7], &[7, 3], &[5], &[5, 7, 7], &[3, 5, 7, 7]],
            ),
            ("ab,bc,cd,de,ef,fg->ag", &[&[2, 3], &[3, 4], &[4, 5], &[5, 6], &[6, 7], &[7, 2]]),
            ("ab,bc,cd,da->", &[&[8, 9], &[9, 3], &[3, 5], &[5, 8]]),
            ("ab,bc,ca,de,ef,fd->", &[&[2, 3], &[3, 4], &[4, 2], &[5, 6], &[6, 7], &[7, 5]]),
            ("ab,cd,ef->", &[&[2, 3], &[4, 5], &[6, 7]]),
            ("a,b,c,ab,bc->", &[&[2], &[3], &[4], &[2, 3], &[3, 4]]),
            ("abc,bcd,cde,def,efg->ag", &[&[2, 3, 4], &[3, 4, 5], &[4, 5, 2], &[5, 2, 3], &[2, 3, 4]]),
        ];
        let branch_all: &[(&str, &[&[usize]])] = &[
            ("cfba,fade,ab->cd", &[&[2, 3, 3, 2], &[3, 2, 2, 4], &[2, 3]]),
            ("bc,b,bc->bc", &[&[64, 9], &[64], &[64, 9]]),
            ("dba,bdc,dcba,adbc->a", &[&[4, 3, 5], &[3, 4, 4], &[4, 4, 3, 5], &[5, 4, 3, 4]]),
            ("dac,bad,cd,cabd->", &[&[9, 2, 2], &[64, 2, 9], &[2, 9], &[2, 2, 64, 9]]),
            ("a,ab,dbca,dab,bd->a", &[&[3], &[3, 4], &[4, 4, 2, 3], &[4, 3, 4], &[4, 4]]),
            ("a,d,fde,bdaf,ec->e", &[&[9], &[9], &[64, 9, 2], &[64, 9, 9, 64], &[2, 9]]),
            ("cb,bca,ac,cb,bac,c->", &[&[5, 3], &[3, 5, 5], &[5, 5], &[5, 3], &[3, 5, 5], &[5]]),
            ("b,acb,c,b,c,c->bc", &[&[9], &[64, 9, 9], &[9], &[9], &[9], &[9]]),
            (
                "cad,bdc,d,acb,bad,ad,bcda->b",
                &[&[4, 3, 2], &[2, 2, 4], &[2], &[3, 4, 2], &[2, 3, 2], &[3, 2], &[2, 4, 2, 3]],
            ),
            ("aeb,bc,bade,ba,e,db,abc->d", &[&[9, 2, 2], &[2, 2], &[2, 9, 64, 2], &[2, 9], &[2], &[64, 2], &[9, 2, 2]]),
        ];
        let branch_2: &[(&str, &[&[usize]])] = &[
            ("bca,cb,ab->ca", &[&[5, 5, 2], &[5, 5], &[2, 5]]),
            ("d,e,gceh->h", &[&[9], &[9], &[2, 9, 9, 2]]),
            ("d,dfh,feh,hcf->cf", &[&[2], &[2, 4, 2], &[4, 2, 2], &[2, 5, 4]]),
            ("cba,a,ca,cb->a", &[&[9, 64, 9], &[9], &[9, 9], &[9, 64]]),
            ("hc,b,dh,hb,cgbh->bhd", &[&[3, 2], &[2], &[5, 3], &[3, 2], &[2, 4, 2, 3]]),
            ("ab,cb,e,adce,d->d", &[&[2, 9], &[64, 9], &[2], &[2, 2, 64, 2], &[2]]),
            ("ef,gfea,b,c,acb,d->gb", &[&[5, 2], &[5, 2, 5, 4], &[3], &[2], &[4, 2, 3], &[2]]),
            ("c,eg,cbfe,c,fhc,d->hf", &[&[64], &[2, 64], &[64, 9, 9, 2], &[64], &[9, 9, 64], &[2]]),
            ("ec,bea,b,dbc,ce,cf,decf->d", &[&[4, 2], &[5, 4, 3], &[5], &[5, 5, 2], &[2, 4], &[2, 2], &[5, 4, 2, 2]]),
            ("fe,c,dg,cedh,hecd,c,e->ed", &[&[9, 64], &[9], &[2, 9], &[9, 64, 2, 64], &[64, 64, 9, 2], &[9], &[64]]),
            (
                "feca,ebd,d,fcad,be,a,da,fcea->f",
                &[&[4, 4, 2, 3], &[4, 5, 2], &[2], &[4, 2, 3, 2], &[5, 4], &[3], &[2, 3], &[4, 2, 4, 3]],
            ),
            (
                "cda,b,cad,cd,b,dbac,c,bac->cba",
                &[&[9, 64, 2], &[9], &[9, 2, 64], &[9, 64], &[9], &[64, 9, 2, 9], &[9], &[9, 2, 9]],
            ),
            (
                "e,gdbe,bafe,fc,d,agbd,c,ae,eacb->b",
                &[&[2], &[5, 2, 5, 2], &[5, 2, 2, 2], &[2, 4], &[2], &[2, 5, 5, 2], &[4], &[2, 2], &[2, 2, 4, 5]],
            ),
            (
                "cb,ac,a,db,dab,cd,dac,a,bad->a",
                &[&[64, 64], &[64, 64], &[64], &[9, 64], &[9, 64, 64], &[64, 9], &[9, 64, 64], &[64], &[64, 64, 9]],
            ),
        ];
        let branch_1: &[(&str, &[&[usize]])] = &[
            ("b,bac,acb->", &[&[2], &[2, 5, 4], &[5, 4, 2]]),
            ("daef,dab,c->c", &[&[64, 9, 64, 64], &[64, 9, 9], &[2]]),
            ("ca,b,c,cba->abc", &[&[3, 2], &[2], &[3], &[3, 2, 2]]),
            ("fihd,giah,d,h->g", &[&[2, 64, 9, 2], &[2, 64, 9, 9], &[2], &[9]]),
            ("c,ce,e,fabc,e->fc", &[&[4], &[4, 2], &[2], &[4, 5, 3, 4], &[2]]),
            ("i,dibg,hdif,fbd,gfd->hig", &[&[64], &[9, 64, 9, 2], &[64, 9, 64, 64], &[64, 9, 9], &[2, 64, 9]]),
            ("dhg,ich,fb,gaf,f,da->g", &[&[4, 3, 3], &[2, 5, 3], &[4, 5], &[3, 5, 4], &[4], &[4, 5]]),
            ("eab,d,e,cde,d,d->b", &[&[9, 2, 64], &[2], &[9], &[9, 2, 9], &[2], &[2]]),
            (
                "fga,g,cbei,adcb,id,b,def->b",
                &[&[5, 4, 3], &[4], &[3, 4, 3, 5], &[3, 3, 3, 4], &[5, 3], &[4], &[3, 3, 5]],
            ),
            (
                "d,badc,ad,b,dabc,b,acd->bc",
                &[&[9], &[64, 64, 9, 2], &[64, 9], &[64], &[9, 64, 64, 2], &[64], &[64, 2, 9]],
            ),
            (
                "ed,c,c,fec,gafc,fcdb,be,ab->g",
                &[&[3, 2], &[2], &[2], &[3, 3, 2], &[3, 3, 3, 2], &[3, 2, 2, 4], &[4, 3], &[3, 4]],
            ),
            (
                "d,bdce,cdea,bead,ba,da,c,e->dcb",
                &[&[9], &[64, 9, 9, 2], &[9, 9, 2, 2], &[64, 2, 2, 9], &[64, 2], &[9, 2], &[9], &[2]],
            ),
            (
                "geh,bf,gf,hgcf,hab,cdh,b,e,c->",
                &[&[2, 2, 3], &[2, 2], &[2, 2], &[3, 2, 2, 2], &[3, 4, 2], &[2, 5, 3], &[2], &[2], &[2]],
            ),
            (
                "ce,f,gbde,f,c,bafc,f,hbef,gcfd->ach",
                &[&[2, 64], &[9], &[64, 2, 9, 64], &[9], &[2], &[2, 9, 9, 2], &[9], &[9, 2, 64, 9], &[64, 2, 9, 9]],
            ),
            (
                "ac,cb,abc,acb,ab,b,ca,cba,abc,ab->abc",
                &[&[2, 4], &[4, 2], &[2, 2, 4], &[2, 4, 2], &[2, 2], &[2], &[4, 2], &[4, 2, 2], &[2, 2, 4], &[2, 2]],
            ),
            (
                "b,cab,ca,cb,ac,c,cb,cb,acb,bca->cba",
                &[&[9], &[64, 9, 9], &[64, 9], &[64, 9], &[9, 64], &[64], &[64, 9], &[64, 9], &[9, 64, 9], &[9, 64, 9]],
            ),
            (
                "c,bac,bc,b,cb,abc,c,bc,cba,bc,a->bac",
                &[&[3], &[3, 3, 3], &[3, 3], &[3], &[3, 3], &[3, 3, 3], &[3], &[3, 3], &[3, 3, 3], &[3, 3], &[3]],
            ),
            (
                "e,d,c,cbe,a,baec,aedb,a,cabe,aec,cdab->b",
                &[
                    &[2],
                    &[2],
                    &[2],
                    &[2, 64, 2],
                    &[64],
                    &[64, 64, 2, 2],
                    &[64, 2, 2, 64],
                    &[64],
                    &[2, 64, 64, 2],
                    &[64, 2, 2],
                    &[2, 2, 64, 64],
                ],
            ),
            (
                "bca,ac,ba,c,acb,cb,ac,bc,abc,c,a,a->",
                &[
                    &[2, 3, 5],
                    &[5, 3],
                    &[2, 5],
                    &[3],
                    &[5, 3, 2],
                    &[3, 2],
                    &[5, 3],
                    &[2, 3],
                    &[5, 2, 3],
                    &[3],
                    &[5],
                    &[5],
                ],
            ),
            (
                "dc,cdb,abcd,acbd,ba,bc,bcd,bcda,b,bdac,ac,bca->",
                &[
                    &[64, 2],
                    &[2, 64, 9],
                    &[2, 9, 2, 64],
                    &[2, 2, 9, 64],
                    &[9, 2],
                    &[9, 2],
                    &[9, 2, 64],
                    &[9, 2, 64, 2],
                    &[9],
                    &[9, 64, 2, 2],
                    &[2, 2],
                    &[9, 2, 2],
                ],
            ),
        ];
        let greedy: &[(&str, &[&[usize]])] = &[
            ("baf,dfab,a->df", &[&[2, 10, 10], &[50, 10, 10, 2], &[10]]),
            ("cba,c,bac->", &[&[50, 10, 50], &[50], &[10, 50, 50]]),
            ("hae,dbe,ch,h->", &[&[2, 3, 10], &[50, 50, 10], &[3, 2], &[2]]),
            ("b,heig,ifh,fga->", &[&[50], &[2, 2, 10, 4], &[10, 3, 2], &[3, 4, 3]]),
            ("c,cab,c,a,bc->ab", &[&[50], &[50, 10, 10], &[50], &[10], &[10, 50]]),
            ("c,abc,ca,abc,abc->cab", &[&[10], &[3, 4, 10], &[10, 3], &[3, 4, 10], &[3, 4, 10]]),
            ("bac,bac,cb,c,bac,abc->a", &[&[4, 2, 2], &[4, 2, 2], &[2, 4], &[2], &[4, 2, 2], &[2, 4, 2]]),
            ("bacd,cd,dca,b,ca,b->bac", &[&[2, 50, 4, 50], &[4, 50], &[50, 4, 50], &[2], &[4, 50], &[2]]),
            (
                "badc,dbac,c,ad,a,cda,bdca->c",
                &[&[10, 2, 2, 3], &[2, 10, 2, 3], &[3], &[2, 2], &[2], &[3, 2, 2], &[10, 2, 3, 2]],
            ),
            (
                "cbea,dc,ab,b,dab,dbc,cdbe->aec",
                &[&[3, 50, 4, 2], &[3, 3], &[2, 50], &[50], &[3, 2, 50], &[3, 50, 3], &[3, 3, 50, 4]],
            ),
            (
                "bhca,hegf,hdec,dfh,gcbe,b,edfa,eh->gbc",
                &[
                    &[4, 3, 10, 4],
                    &[3, 50, 3, 2],
                    &[3, 4, 50, 10],
                    &[4, 2, 3],
                    &[3, 10, 4, 50],
                    &[4],
                    &[50, 4, 2, 4],
                    &[50, 3],
                ],
            ),
            (
                "eb,eca,fe,bfc,fabe,ebad,a,f->fd",
                &[&[50, 10], &[50, 50, 10], &[4, 50], &[10, 4, 50], &[4, 10, 10, 50], &[50, 10, 10, 10], &[10], &[4]],
            ),
            (
                "ae,acb,e,cd,deab,db,bcd,bea,edab->d",
                &[
                    &[2, 10],
                    &[2, 50, 50],
                    &[10],
                    &[50, 50],
                    &[50, 10, 2, 50],
                    &[50, 50],
                    &[50, 50, 50],
                    &[50, 10, 2],
                    &[10, 50, 2, 50],
                ],
            ),
            (
                "dage,eg,efab,g,i,chfd,cai,ied,efi->bdf",
                &[
                    &[2, 3, 3, 50],
                    &[50, 3],
                    &[50, 4, 3, 2],
                    &[3],
                    &[3],
                    &[3, 2, 4, 2],
                    &[3, 3, 3],
                    &[3, 50, 2],
                    &[50, 4, 3],
                ],
            ),
            (
                "bi,igab,afdi,d,c,g,cb,dfga,aeg,c->",
                &[
                    &[10, 2],
                    &[2, 10, 2, 10],
                    &[2, 3, 50, 2],
                    &[50],
                    &[4],
                    &[10],
                    &[4, 10],
                    &[50, 3, 10, 2],
                    &[2, 2, 10],
                    &[4],
                ],
            ),
            (
                "efj,hbjf,hif,bgea,gia,cda,chbj,if,efb,c->i",
                &[
                    &[50, 50, 10],
                    &[50, 10, 10, 50],
                    &[50, 10, 50],
                    &[10, 2, 50, 4],
                    &[2, 10, 4],
                    &[3, 3, 4],
                    &[3, 50, 10, 10],
                    &[10, 50],
                    &[50, 50, 10],
                    &[3],
                ],
            ),
            (
                "hjb,bcge,ehgc,bai,jg,fad,ihcg,g,i,ecdb,gc->",
                &[
                    &[50, 50, 50],
                    &[50, 50, 10, 2],
                    &[2, 50, 10, 50],
                    &[50, 50, 4],
                    &[50, 10],
                    &[2, 50, 4],
                    &[4, 50, 50, 10],
                    &[10],
                    &[4],
                    &[2, 50, 4, 50],
                    &[10, 50],
                ],
            ),
            (
                "bc,cb,bc,ba,c,acb,acb,cb,cb,a,acb->ab",
                &[
                    &[3, 10],
                    &[10, 3],
                    &[3, 10],
                    &[3, 3],
                    &[10],
                    &[3, 10, 3],
                    &[3, 10, 3],
                    &[10, 3],
                    &[10, 3],
                    &[3],
                    &[3, 10, 3],
                ],
            ),
            (
                "bcad,ba,cbad,acdb,cdab,cbda,d,acb,db,a,adcb,cb,d,bac,dbca,b->",
                &[
                    &[50, 4, 3, 10],
                    &[50, 3],
                    &[4, 50, 3, 10],
                    &[3, 4, 10, 50],
                    &[4, 10, 3, 50],
                    &[4, 50, 10, 3],
                    &[10],
                    &[3, 4, 50],
                    &[10, 50],
                    &[3],
                    &[3, 10, 4, 50],
                    &[4, 50],
                    &[10],
                    &[50, 3, 4],
                    &[10, 50, 4, 3],
                    &[50],
                ],
            ),
            (
                "adc,a,acd,d,ad,ac,dcb,db,d,abcd,a,da,a,cadb,c,d->b",
                &[
                    &[2, 2, 50],
                    &[2],
                    &[2, 50, 2],
                    &[2],
                    &[2, 2],
                    &[2, 50],
                    &[2, 50, 4],
                    &[2, 4],
                    &[2],
                    &[2, 4, 50, 2],
                    &[2],
                    &[2, 2],
                    &[2],
                    &[50, 2, 2, 4],
                    &[50],
                    &[2],
                ],
            ),
            (
                "geb,hfea,eagd,d,h,abdf,cad,bhfg,abdf,hb,fd,ad,hfe,h,h,b,dgeb,gch,ab,h->",
                &[
                    &[10, 3, 3],
                    &[4, 2, 3, 50],
                    &[3, 50, 10, 50],
                    &[50],
                    &[4],
                    &[50, 3, 50, 2],
                    &[2, 50, 50],
                    &[3, 4, 2, 10],
                    &[50, 3, 50, 2],
                    &[4, 3],
                    &[2, 50],
                    &[50, 50],
                    &[4, 2, 3],
                    &[4],
                    &[4],
                    &[3],
                    &[50, 10, 3, 3],
                    &[10, 2, 4],
                    &[50, 3],
                    &[4],
                ],
            ),
            (
                "aehi,acbi,b,bhj,gfj,gaeh,gbha,fb,ce,cgjb,bdfj,ei,ei,je,dgha,ie,dgfb,he,g,cd->eh",
                &[
                    &[10, 3, 4, 50],
                    &[10, 4, 2, 50],
                    &[2],
                    &[2, 4, 3],
                    &[50, 10, 3],
                    &[50, 10, 3, 4],
                    &[50, 2, 4, 10],
                    &[10, 2],
                    &[4, 3],
                    &[4, 50, 3, 2],
                    &[2, 50, 10, 3],
                    &[3, 50],
                    &[3, 50],
                    &[3, 3],
                    &[50, 50, 4, 10],
                    &[50, 3],
                    &[50, 50, 10, 2],
                    &[4, 3],
                    &[50],
                    &[4, 50],
                ],
            ),
            (
                "bd,c,da,abd,bca,dbac,cdba,a,acdb,dab,d,badc,c,bdc,b,bad,bdc,cbd,dbca,badc,cd,cda,c,c->d",
                &[
                    &[2, 50],
                    &[4],
                    &[50, 3],
                    &[3, 2, 50],
                    &[2, 4, 3],
                    &[50, 2, 3, 4],
                    &[4, 50, 2, 3],
                    &[3],
                    &[3, 4, 50, 2],
                    &[50, 3, 2],
                    &[50],
                    &[2, 3, 50, 4],
                    &[4],
                    &[2, 50, 4],
                    &[2],
                    &[2, 3, 50],
                    &[2, 50, 4],
                    &[4, 2, 50],
                    &[50, 2, 4, 3],
                    &[2, 3, 50, 4],
                    &[4, 50],
                    &[4, 50, 3],
                    &[4],
                    &[4],
                ],
            ),
            (
                "bc,b,abc,acb,cb,ab,cba,cb,acb,c,a,bc,ab,ca,cab,bca,bca,abc,cba,cab,c,bc,bac,bc->a",
                &[
                    &[50, 4],
                    &[50],
                    &[10, 50, 4],
                    &[10, 4, 50],
                    &[4, 50],
                    &[10, 50],
                    &[4, 50, 10],
                    &[4, 50],
                    &[10, 4, 50],
                    &[4],
                    &[10],
                    &[50, 4],
                    &[10, 50],
                    &[4, 10],
                    &[4, 10, 50],
                    &[50, 4, 10],
                    &[50, 4, 10],
                    &[10, 50, 4],
                    &[4, 50, 10],
                    &[4, 10, 50],
                    &[4],
                    &[50, 4],
                    &[50, 10, 4],
                    &[50, 4],
                ],
            ),
        ];
        for (strategy, cases) in [
            (EinsumPathStrategy::Auto, auto),
            (EinsumPathStrategy::AutoHighQuality, auto_high_quality),
            (EinsumPathStrategy::Optimal, optimal),
            (EinsumPathStrategy::DynamicProgramming, dynamic_programming),
            (EinsumPathStrategy::Branch(None), branch_all),
            (EinsumPathStrategy::Branch(Some(2)), branch_2),
            (EinsumPathStrategy::Branch(Some(1)), branch_1),
            (EinsumPathStrategy::Greedy, greedy),
        ] {
            for (subscripts, shapes) in cases {
                let specification = subscripts.parse::<EinsumSpecification>().unwrap();
                let input_types = static_types(DataType::F64, shapes);
                let options = EinsumOptions::new().with_path_strategy(strategy.clone());
                let plan = specification.plan(&input_types, &options).unwrap();
                assert_eq!(
                    specification.plan(&input_types, &options).unwrap().path(),
                    plan.path(),
                    "{strategy:?} {subscripts}",
                );
                let explicit =
                    EinsumOptions::new().with_path_strategy(EinsumPathStrategy::Explicit(plan.path().to_vec()));
                assert_eq!(
                    specification.plan(&input_types, &explicit).unwrap().output_type(),
                    plan.output_type(),
                    "{strategy:?} {subscripts}",
                );

                // Reuse the selected path on small arrays of exact integers, preserving singleton broadcasting.
                // The unoptimized contraction provides an independent order for the numerical comparison.
                let inputs = shapes
                    .iter()
                    .enumerate()
                    .map(|(index, shape)| {
                        let shape = shape.iter().map(|extent| (*extent).min(2)).collect::<Vec<_>>();
                        reference_input(index, &shape)
                    })
                    .collect::<Vec<_>>();
                let unoptimized = EinsumOptions::new().with_path_strategy(EinsumPathStrategy::Unoptimized);
                assert_eq!(
                    plan.execute(&inputs),
                    Array::einsum_with_options(&specification, inputs.iter(), &unoptimized),
                    "{strategy:?} {subscripts}",
                );
            }
        }
    }

    #[test]
    fn test_einsum_path_strategy_select_path_quality() {
        // An uneven matrix chain has a known optimum of 4,000 scalar operations, while the unoptimized order
        // costs 220,000. Each strategy must find the inexpensive order on this simple case.
        let specification = "ab,bc,cd->ad".parse::<EinsumSpecification>().unwrap();
        let input_types = [
            ArrayType::new_static(DataType::F32, [100, 10]),
            ArrayType::new_static(DataType::F32, [10, 100]),
            ArrayType::new_static(DataType::F32, [100, 1]),
        ];
        for strategy in [
            EinsumPathStrategy::Auto,
            EinsumPathStrategy::AutoHighQuality,
            EinsumPathStrategy::Optimal,
            EinsumPathStrategy::DynamicProgramming,
            EinsumPathStrategy::Branch(None),
            EinsumPathStrategy::Branch(Some(2)),
            EinsumPathStrategy::Branch(Some(1)),
            EinsumPathStrategy::Greedy,
            EinsumPathStrategy::RandomGreedy(8),
        ] {
            let options = EinsumOptions::new().with_path_strategy(strategy.clone());
            assert_eq!(path_cost(&specification.plan(&input_types, &options).unwrap()).0, 4_000, "{strategy:?}");
        }
        let options = EinsumOptions::new().with_path_strategy(EinsumPathStrategy::Unoptimized);
        assert_eq!(path_cost(&specification.plan(&input_types, &options).unwrap()).0, 220_000);
    }

    #[test]
    fn test_einsum_path_strategy_optimal_ssa_path() {
        /// Enumerates every binary path without pruning or caching and returns its minimum scalar operation count.
        fn minimum_cost(
            specification: &EinsumSpecification,
            input_types: &[ArrayType],
            remaining: usize,
            path: &mut Vec<EinsumPathStep>,
        ) -> u128 {
            if remaining == 1 {
                let options = EinsumOptions::new().with_path_strategy(EinsumPathStrategy::Explicit(path.clone()));
                return path_cost(&specification.plan(input_types, &options).unwrap()).0;
            }
            let mut minimum = u128::MAX;
            for first in 0..remaining {
                for second in first + 1..remaining {
                    path.push(EinsumPathStep::Contraction(first, second));
                    minimum = minimum.min(minimum_cost(specification, input_types, remaining - 1, path));
                    path.pop();
                }
            }
            minimum
        }

        // The search finds the minimum cost of every path, including where identical inputs repeat labels that the
        // result of a contraction must keep, which is part of the key of its cached assessments.
        let cases: &[(&str, &[&[usize]])] = &[
            ("ij,jk,kl->il", &[&[2, 3], &[3, 4], &[4, 2]]),
            ("d,abcd,abcd,abcd,bc->ab", &[&[8], &[2, 3, 4, 8], &[2, 3, 4, 8], &[2, 3, 4, 8], &[3, 4]]),
            ("a,a,a,a,a->", &[&[3], &[3], &[3], &[3], &[3]]),
            ("ab,ac,ad,bc,cd->bd", &[&[2, 3], &[2, 4], &[2, 2], &[3, 4], &[4, 2]]),
            ("ab,bc,cd,de,ef,fa->", &[&[2, 3], &[3, 2], &[2, 3], &[3, 2], &[2, 3], &[3, 2]]),
            ("a,b,b->", &[&[0], &[2], &[2]]),
            ("a,b,c->abc", &[&[2], &[3], &[4]]),
            (",,,,->", &[&[], &[], &[], &[], &[]]),
            ("ab,b,ab,b->a", &[&[2, 3], &[1], &[2, 3], &[3]]),
        ];
        for (subscripts, shapes) in cases {
            let input_types = static_types(DataType::F32, shapes);
            let specification = subscripts.parse::<EinsumSpecification>().unwrap();
            let options = EinsumOptions::new().with_path_strategy(EinsumPathStrategy::Optimal);
            let plan = specification.plan(&input_types, &options).unwrap();
            assert_eq!(
                path_cost(&plan).0,
                minimum_cost(&specification, &input_types, shapes.len(), &mut Vec::new()),
                "{subscripts}",
            );
        }

        // All combinations of four inputs over two labels exercise ties and changing contexts of remaining labels.
        for signature in 0..256usize {
            let labels = ["", "a", "b", "ab"];
            let inputs = (0..4).map(|input| labels[signature >> (2 * input) & 3]).collect::<Vec<_>>();
            let specification = inputs.join(",").parse::<EinsumSpecification>().unwrap();
            let input_types = inputs
                .iter()
                .map(|labels| {
                    let shape = labels.chars().map(|label| if label == 'a' { 2 } else { 3 }).collect::<Vec<_>>();
                    ArrayType::new_static(DataType::F32, shape)
                })
                .collect::<Vec<_>>();
            let options = EinsumOptions::new().with_path_strategy(EinsumPathStrategy::Optimal);
            let plan = specification.plan(&input_types, &options).unwrap();
            assert_eq!(
                path_cost(&plan).0,
                minimum_cost(&specification, &input_types, 4, &mut Vec::new()),
                "{specification}",
            );
        }
    }

    #[test]
    fn test_einsum_path_strategy_dynamic_programming_path() {
        // The dynamic programming search is exact within a group of connected inputs only. It combines the results
        // of the groups from the smallest one up, like `opt_einsum`, which can cost more than another order. The
        // inputs below share no summed label, so each is its own group.
        let grouped = "ab,ab,cd,cd->abcd".parse::<EinsumSpecification>().unwrap();
        let grouped_types = vec![ArrayType::new_static(DataType::F32, [10, 10]); 4];
        let options = EinsumOptions::new().with_path_strategy(EinsumPathStrategy::DynamicProgramming);
        let grouped_plan = grouped.plan(&grouped_types, &options).unwrap();
        assert_eq!(grouped_plan.path(), steps(&[(0, 1), (0, 2), (0, 1)]));
        assert_eq!(path_cost(&grouped_plan).0, 20_100);
        let pairs = EinsumOptions::new().with_path_strategy(EinsumPathStrategy::explicit([(0, 1), (0, 1), (0, 1)]));
        assert_eq!(path_cost(&grouped.plan(&grouped_types, &pairs).unwrap()).0, 10_200);

        // Within a group, the search minimizes multiplications and leaves out the additions of contractions that
        // sum a label, like `opt_einsum`. Counting both, another path without outer products is cheaper below.
        let connected = "ad,ade,abcde,ac->bc".parse::<EinsumSpecification>().unwrap();
        let connected_types = static_types(DataType::F32, &[&[2, 2], &[2, 2, 3], &[2, 5, 5, 2, 3], &[2, 5]]);
        let connected_plan = connected.plan(&connected_types, &options).unwrap();
        assert_eq!(connected_plan.path(), steps(&[(0, 1), (0, 2), (0, 1)]));
        assert_eq!(path_cost(&connected_plan).0, 712);
        let cheaper = EinsumOptions::new().with_path_strategy(EinsumPathStrategy::explicit([(0, 1), (1, 2), (0, 1)]));
        assert_eq!(path_cost(&connected.plan(&connected_types, &cheaper).unwrap()).0, 672);

        // The dynamic programming search does not give up on einsums with an empty input, where `opt_einsum` fails,
        // and it searches every group of connected inputs on its own, so their total number is not limited.
        let empty = [reference_input(0, &[0]), reference_input(1, &[2]), reference_input(2, &[2])];
        for strategy in [EinsumPathStrategy::AutoHighQuality, EinsumPathStrategy::DynamicProgramming] {
            let options = EinsumOptions::new().with_path_strategy(strategy.clone());
            assert_eq!(
                Array::einsum_with_options(&"a,b,b->".parse().unwrap(), empty.iter(), &options),
                Ok(Array::scalar(0.0f64).unwrap()),
                "{strategy:?}",
            );
        }
        let scalars = vec![Array::scalar(1.0f64).unwrap(); 3];
        let inputs = empty.iter().chain(&scalars).collect::<Vec<_>>();
        let options = EinsumOptions::new().with_path_strategy(EinsumPathStrategy::AutoHighQuality);
        assert_eq!(
            Array::einsum_with_options(&"a,b,b,,,->".parse().unwrap(), inputs, &options),
            Ok(Array::scalar(0.0f64).unwrap()),
        );
        let subscripts = format!("{}->", vec![""; 129].join(","));
        let shapes = vec![&[][..]; 129];
        assert_eq!(planned_path(&subscripts, &shapes, EinsumPathStrategy::DynamicProgramming).len(), 128);

        // A group may hold at most as many connected inputs as the subsets of the search can represent.
        let subscripts = format!("{}->", vec!["a"; 129].join(","));
        let input_types = vec![ArrayType::new_static(DataType::F32, [2]); 129];
        let options = EinsumOptions::new().with_path_strategy(EinsumPathStrategy::DynamicProgramming);
        assert_eq!(
            subscripts.parse::<EinsumSpecification>().unwrap().plan(&input_types, &options),
            Err(ProgramError::UnsupportedOperation {
                message: "`einsum` dynamic programming path search supports at most 128 connected inputs but got 129"
                    .to_string(),
            }),
        );
    }

    #[test]
    fn test_einsum_path_strategy_dynamic_programming_path_unconnected_inputs() {
        // Unconnected inputs are combined one after the other, so their contraction tree is as deep as their number.
        // Building, unrolling, and dropping it must not recurse, which a thread with a small stack checks. A tree of
        // nested values overflows this stack when it is dropped.
        let count = 4000;
        let planner = std::thread::Builder::new().stack_size(64 * 1024).spawn(move || {
            let specification = EinsumSpecification::from_labels(vec![Vec::new(); count], Some(Vec::new())).unwrap();
            let input_types = vec![ArrayType::new_static(DataType::F32, Vec::<usize>::new()); count];
            let options = EinsumOptions::new().with_path_strategy(EinsumPathStrategy::DynamicProgramming);
            specification.plan(&input_types, &options).unwrap().path().to_vec()
        });
        let path = planner.unwrap().join().unwrap();
        assert_eq!(path.len(), count - 1);
        assert!(path.iter().all(|step| matches!(step, EinsumPathStep::Contraction(_, _))));
    }

    #[test]
    fn test_einsum_path_strategy_noisy_greedy_ssa_path() {
        // Equal candidate costs make the first choice uniform over the three input pairs. Its result must agree
        // with the shared random sampler, independently of the normal perturbations and the search's later steps.
        let inputs = ["ab", "ac", "bc"].map(|labels| labels.chars().collect::<BTreeSet<_>>());
        let output = BTreeSet::new();
        let sizes = [('a', 1), ('b', 1), ('c', 1)].into_iter().collect::<BTreeMap<_, _>>();
        let sample_type = ArrayType::new_static(DataType::F64, [2]);
        let mut first_steps = BTreeSet::new();
        for seed in 1u64..=8 {
            let mut state = Array::from_elements(RandomAlgorithm::ThreeFry.state_type(), &[seed, 0]).unwrap();
            let mut repeated_state = state.clone();
            let (_, samples) = state.random_uniform(&sample_type).unwrap();
            let first_sample = samples.elements::<f64>().unwrap()[0];
            let expected = [(0, 1), (0, 2), (1, 2)][(first_sample * 3.0) as usize];
            let path = EinsumPathStrategy::noisy_greedy_ssa_path(&inputs, &output, &sizes, Some(&mut state)).unwrap();
            assert_eq!(path.len(), 2);
            assert_eq!(path[0], expected);
            first_steps.insert(path[0]);
            assert_eq!(
                EinsumPathStrategy::noisy_greedy_ssa_path(&inputs, &output, &sizes, Some(&mut repeated_state)),
                Ok(path),
            );
            assert_eq!(state, repeated_state);
        }

        // The eight seeds select every pair first.
        assert_eq!(first_steps, BTreeSet::from([(0, 1), (0, 2), (1, 2)]));

        // Sampling errors are returned through planning instead of panicking or silently using another generator.
        let mut invalid_state = Array::scalar(0u64).unwrap();
        let expected = invalid_state.random_uniform(&sample_type).unwrap_err();
        assert_eq!(
            EinsumPathStrategy::noisy_greedy_ssa_path(&inputs, &output, &sizes, Some(&mut invalid_state)),
            Err(expected),
        );
    }

    #[test]
    fn test_einsum_path_strategy_random_greedy_ssa_path() {
        // The randomized search is deterministic, starts from the greedy search, and finds cheaper paths below with
        // more repetitions.
        let subscripts = "ab,bc,cd,de,ef,fa,ace,bdf->";
        let shapes: &[&[usize]] = &[&[2, 3], &[3, 4], &[4, 5], &[5, 2], &[2, 3], &[3, 2], &[2, 4, 2], &[3, 5, 3]];
        let random = planned_path(subscripts, shapes, EinsumPathStrategy::RandomGreedy(32));
        assert_eq!(random, planned_path(subscripts, shapes, EinsumPathStrategy::RandomGreedy(32)));
        assert_eq!(
            planned_path(subscripts, shapes, EinsumPathStrategy::RandomGreedy(1)),
            planned_path(subscripts, shapes, EinsumPathStrategy::Greedy),
        );
        let specification = subscripts.parse::<EinsumSpecification>().unwrap();
        let input_types = static_types(DataType::F64, shapes);
        let cost = |strategy: EinsumPathStrategy| {
            let options = EinsumOptions::new().with_path_strategy(strategy);
            path_cost(&specification.plan(&input_types, &options).unwrap())
        };
        assert_eq!(cost(EinsumPathStrategy::Greedy), (1068, 60));
        assert_eq!(cost(EinsumPathStrategy::RandomGreedy(32)), (1044, 60));
        assert_eq!(cost(EinsumPathStrategy::RandomGreedy(128)), (988, 60));

        // The randomized paths compute the einsum.
        let inputs = shapes.iter().enumerate().map(|(index, shape)| reference_input(index, shape)).collect::<Vec<_>>();
        let expected = Array::einsum(subscripts, inputs.iter()).unwrap();
        for strategy in [EinsumPathStrategy::RandomGreedy(32), EinsumPathStrategy::RandomGreedy(128)] {
            let options = EinsumOptions::new().with_path_strategy(strategy.clone());
            assert_eq!(
                Array::einsum_with_options(&specification, inputs.iter(), &options),
                Ok(expected.clone()),
                "{strategy:?}",
            );
        }
    }

    #[test]
    fn test_einsum_options_new() {
        let options = EinsumOptions::new();
        assert_eq!(options, EinsumOptions::default());
        assert_eq!(options.path_strategy(), &EinsumPathStrategy::Auto);
        assert_eq!(options.accumulation_type(), None);
        assert_eq!(options.precision(), DotPrecision::default());
        assert_eq!(options.output_sharding(), None);
    }

    #[test]
    fn test_einsum_options_with_path_strategy() {
        let options = EinsumOptions::new().with_path_strategy(EinsumPathStrategy::Greedy);
        assert_eq!(options.path_strategy(), &EinsumPathStrategy::Greedy);
        assert_ne!(options, EinsumOptions::new());
    }

    #[test]
    fn test_einsum_options_with_accumulation_type() {
        // An accumulation type can be requested and reset with `None`.
        let options = EinsumOptions::new().with_accumulation_type(DataType::F32);
        assert_eq!(options.accumulation_type(), Some(DataType::F32));
        assert_ne!(options, EinsumOptions::new());
        let options = options.with_accumulation_type(None::<DataType>);
        assert_eq!(options.accumulation_type(), None);
        assert_eq!(options, EinsumOptions::new());
    }

    #[test]
    fn test_einsum_options_with_precision() {
        let options = EinsumOptions::new().with_precision(DotAlgorithmPreset::BF16_BF16_F32);
        assert_eq!(options.precision(), DotPrecision::Preset(DotAlgorithmPreset::BF16_BF16_F32));
        assert_ne!(options, EinsumOptions::new());
    }

    #[test]
    fn test_einsum_options_with_output_sharding() {
        // An output sharding can be requested and reset with `None`.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding = Sharding::new(mesh, vec![ShardingDimension::sharded(["x"])]).unwrap();
        let options = EinsumOptions::new().with_output_sharding(sharding.clone());
        assert_eq!(options.output_sharding(), Some(&sharding));
        assert_ne!(options, EinsumOptions::new());
        let options = options.with_output_sharding(None::<Sharding>);
        assert_eq!(options.output_sharding(), None);
        assert_eq!(options, EinsumOptions::new());
    }

    #[test]
    fn test_einsum_plan_specification() {
        let specification = "ii".parse::<EinsumSpecification>().unwrap();
        let plan = specification.plan(&static_types(DataType::F32, &[&[3, 3]]), &EinsumOptions::new()).unwrap();
        assert_eq!(plan.specification(), &specification);
        assert_eq!(plan.specification().to_string(), "ii");
    }

    #[test]
    fn test_einsum_plan_options() {
        let specification = "ii".parse::<EinsumSpecification>().unwrap();
        let input_types = static_types(DataType::F32, &[&[3, 3]]);
        assert_eq!(specification.plan(&input_types, &EinsumOptions::new()).unwrap().options(), &EinsumOptions::new());
        let options = EinsumOptions::new()
            .with_path_strategy(EinsumPathStrategy::Greedy)
            .with_accumulation_type(DataType::F64);
        assert_eq!(specification.plan(&input_types, &options).unwrap().options(), &options);
    }

    #[test]
    fn test_einsum_plan_input_labels() {
        assert_eq!(
            static_plan("ij,jk->ik", &[&[2, 3], &[3, 4]]).unwrap().input_labels(),
            [vec!['i', 'j'], vec!['j', 'k']],
        );

        // Ellipses expand to the last of as many unused symbols as the largest input rank, aligned at their last
        // axes.
        assert_eq!(
            static_plan("...ij,...jk->...ik", &[&[5, 6, 2, 3], &[6, 3, 4]]).unwrap().input_labels(),
            [vec!['c', 'd', 'i', 'j'], vec!['d', 'j', 'k']],
        );
        assert_eq!(
            static_plan("...a,...a", &[&[2, 3, 4], &[3, 4]]).unwrap().input_labels(),
            [vec!['c', 'd', 'a'], vec!['d', 'a']],
        );
        assert_eq!(static_plan("...", &[&[2, 3]]).unwrap().input_labels(), [vec!['a', 'b']]);
        assert_eq!(static_plan("i...->...", &[&[2]]).unwrap().input_labels(), [vec!['i']]);
    }

    #[test]
    fn test_einsum_plan_output_labels() {
        // An explicit output keeps its labels. The implicit output holds the labels that appear once, in the order of
        // their characters, so uppercase labels precede lowercase ones.
        assert_eq!(static_plan("ij,jk->ki", &[&[2, 3], &[3, 4]]).unwrap().output_labels(), ['k', 'i']);
        assert_eq!(static_plan("ba,Ab", &[&[2, 3], &[4, 2]]).unwrap().output_labels(), ['A', 'a']);
        assert_eq!(static_plan("ij,ji", &[&[2, 3], &[3, 2]]).unwrap().output_labels(), Vec::<char>::new());
        assert_eq!(static_plan("ii", &[&[3, 3]]).unwrap().output_labels(), Vec::<char>::new());

        // The implicit output starts with the axes of the longest ellipsis, even where an input repeats them.
        assert_eq!(
            static_plan("...ij,...jk->...ik", &[&[5, 6, 2, 3], &[6, 3, 4]]).unwrap().output_labels(),
            ['c', 'd', 'i', 'k'],
        );
        assert_eq!(static_plan("...a,...a", &[&[2, 3, 4], &[3, 4]]).unwrap().output_labels(), ['c', 'd']);
        assert_eq!(static_plan("...", &[&[2, 3]]).unwrap().output_labels(), ['a', 'b']);
        assert_eq!(static_plan("i...->...", &[&[2]]).unwrap().output_labels(), Vec::<char>::new());
    }

    #[test]
    fn test_einsum_plan_path() {
        // One input is reduced on its own and two inputs need one pairwise contraction.
        assert_eq!(static_plan("ii", &[&[3, 3]]).unwrap().path(), steps(&[0]));
        let matrix_product = static_plan("ij,jk->ik", &[&[2, 3], &[3, 4]]).unwrap();
        assert_eq!(matrix_product.path(), steps(&[(0, 1)]));
    }

    #[test]
    fn test_einsum_plan_output_type() {
        let plan = |subscripts: &str, input_types: &[ArrayType], options: EinsumOptions| {
            subscripts.parse::<EinsumSpecification>().unwrap().plan(input_types, &options).unwrap()
        };
        let matrix =
            |data_type: DataType, rows: usize, columns: usize| ArrayType::new_static(data_type, [rows, columns]);

        // The output has the extents of its labels and the element type of the inputs.
        let types = [matrix(DataType::F32, 2, 3), matrix(DataType::F32, 3, 4), matrix(DataType::F32, 4, 5)];
        assert_eq!(plan("ij,jk,kl->li", &types, EinsumOptions::new()).output_type(), Ok(matrix(DataType::F32, 5, 2)));
        assert_eq!(plan("ij,jk,kl", &types, EinsumOptions::new()).output_type(), Ok(matrix(DataType::F32, 2, 5)));
        assert_eq!(
            plan("ii->", &[matrix(DataType::I32, 3, 3)], EinsumOptions::new()).output_type(),
            Ok(ArrayType::scalar(DataType::I32)),
        );

        // An accumulation type is the element type of the output, including for an einsum without a contraction.
        let options = EinsumOptions::new().with_accumulation_type(DataType::F32);
        let narrow = [matrix(DataType::BF16, 2, 3), matrix(DataType::BF16, 3, 4), matrix(DataType::BF16, 4, 5)];
        assert_eq!(plan("ij,jk,kl->il", &narrow, options.clone()).output_type(), Ok(matrix(DataType::F32, 2, 5)));
        assert_eq!(plan("ij->ji", &narrow[..1], options).output_type(), Ok(matrix(DataType::F32, 3, 2)));

        // The inferred type is the type of the value that the plan produces.
        let inputs = [reference_input(0, &[2, 3]), reference_input(1, &[3, 4]), reference_input(2, &[4, 5])];
        let input_types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
        let plan = plan("ij,jk,kl->li", &input_types, EinsumOptions::new());
        assert_eq!(plan.execute(&inputs).unwrap().r#type().into_owned(), plan.output_type().unwrap());

        // Invalid steps are reported without executing them.
        let options = EinsumOptions::new().with_precision(DotAlgorithmPreset::F32_F32_F32);
        let complex = [matrix(DataType::C64, 2, 3), matrix(DataType::C64, 3, 4)];
        let plan = "ij,jk".parse::<EinsumSpecification>().unwrap().plan(&complex, &options).unwrap();
        assert_eq!(
            plan.output_type(),
            Err(ProgramError::Type(TypeError::invalid(
                "`dot` algorithms require real or Boolean inputs but got `c64` and `c64`",
            ))),
        );
    }

    #[test]
    fn test_einsum_plan_execute() {
        // A plan can be executed any number of times, including on other inputs with the same ranks.
        let specification = "ij,jk->ik".parse::<EinsumSpecification>().unwrap();
        let inputs = [reference_input(0, &[2, 3]), reference_input(1, &[3, 2])];
        let input_types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
        let plan = specification.plan(&input_types, &EinsumOptions::new()).unwrap();
        let expected = Array::matrix(2, 2, vec![8.0, -1.0, -15.0, 2.0]).unwrap();
        assert_eq!(plan.execute(&inputs), Ok(expected.clone()));
        assert_eq!(plan.execute(&inputs), Ok(expected));
        let others = [Array::matrix(1, 2, vec![1.0, 2.0]).unwrap(), Array::matrix(2, 1, vec![3.0, 4.0]).unwrap()];
        assert_eq!(plan.execute(&others), Ok(Array::matrix(1, 1, vec![11.0]).unwrap()));
    }

    #[test]
    fn test_einsum_plan_execute_validation() {
        // The number of inputs and their ranks must match the plan.
        let product = "ij,jk->ik"
            .parse::<EinsumSpecification>()
            .unwrap()
            .plan(&static_types(DataType::F64, &[&[2, 3], &[3, 2]]), &EinsumOptions::new())
            .unwrap();
        let inputs = [reference_input(0, &[2, 3]), reference_input(1, &[3, 2])];
        assert_eq!(
            product.execute(&inputs[..1]),
            Err(ProgramError::Type(TypeError::invalid("`einsum` subscripts `ij,jk->ik` have 2 inputs but got 1"))),
        );
        assert_eq!(
            product.execute(&[inputs[0].clone(), Array::vector(vec![1.0, 2.0, 3.0]).unwrap()]),
            Err(ProgramError::Type(TypeError::invalid(
                "`einsum` subscript 1 of `ij,jk->ik` does not match the rank 1 of its input",
            ))),
        );

        // A plan that is reused for other inputs validates their ranks and label extents like a new plan would.
        assert_eq!(
            product.execute(&[reference_input(0, &[2, 3]), reference_input(1, &[4, 2])]),
            Err(ProgramError::Type(TypeError::invalid(
                "`einsum` label `j` has extent `4` in input 1 but extent `3` in an earlier input",
            ))),
        );
        let diagonal = "ii->i"
            .parse::<EinsumSpecification>()
            .unwrap()
            .plan(&[ArrayType::new_static(DataType::F64, [2, 2])], &EinsumOptions::new())
            .unwrap();
        let square = reference_input(0, &[3, 3]);
        assert_eq!(diagonal.execute(std::slice::from_ref(&square)), Array::einsum("ii->i", [&square]));
        assert_eq!(
            diagonal.execute(&[reference_input(0, &[2, 3])]),
            Err(ProgramError::Type(TypeError::invalid(
                "`einsum` label `i` is repeated in input 0 of type `f64[2, 3]` along axes with different extents",
            ))),
        );
        assert_eq!(
            diagonal.execute(&[reference_input(0, &[2])]),
            Err(ProgramError::Type(TypeError::invalid(
                "`einsum` subscript 0 of `ii->i` does not match the rank 1 of its input",
            ))),
        );
    }

    #[test]
    fn test_einsum_plan_execute_staging() {
        let stage = |subscripts: &str, shapes: &[&[usize]], options: EinsumOptions, data_type: DataType| {
            let (_, program) = ArrayContext::trace(
                |inputs: Vec<DomainTracer<ArrayContext>>| {
                    let input_types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
                    subscripts.parse::<EinsumSpecification>()?.plan(&input_types, &options)?.execute(&inputs)
                },
                static_types(data_type, shapes),
            )
            .unwrap();
            program.to_flat_program().to_string()
        };

        // A matrix product is one dot of its inputs in their order.
        assert_eq!(
            stage("ij,jk->ik", &[&[2, 3], &[3, 4]], EinsumOptions::new(), DataType::F64),
            indoc! {"
                lambda %0:f64[2, 3], %1:f64[3, 4] .
                let %2:f64[2, 4] = dot [
                    dimensions=(lhs_contracting=[1], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                ] %0 %1
                in (%2)
            "}
            .trim_end(),
        );

        // Exchanging the inputs of the contraction produces the output order without a transpose, like in JAX.
        assert_eq!(
            stage("ijk,kl->ijl", &[&[2, 3, 4], &[4, 5]], EinsumOptions::new(), DataType::F64),
            indoc! {"
                lambda %0:f64[2, 3, 4], %1:f64[4, 5] .
                let %2:f64[2, 3, 5] = dot [
                    dimensions=(lhs_contracting=[2], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                ] %0 %1
                in (%2)
            "}
            .trim_end(),
        );
        assert_eq!(
            stage("ij,jk->ki", &[&[2, 3], &[3, 4]], EinsumOptions::new(), DataType::F64),
            indoc! {"
                lambda %0:f64[2, 3], %1:f64[3, 4] .
                let %2:f64[4, 2] = dot [
                    dimensions=(lhs_contracting=[0], rhs_contracting=[1], lhs_batching=[], rhs_batching=[]),
                ] %1 %0
                in (%2)
            "}
            .trim_end(),
        );

        // A transpose follows only when neither order of the inputs produces the output order.
        assert_eq!(
            stage("ijk,kl->jil", &[&[2, 3, 4], &[4, 5]], EinsumOptions::new(), DataType::F64),
            indoc! {"
                lambda %0:f64[2, 3, 4], %1:f64[4, 5] .
                let %2:f64[5, 2, 3] = dot [
                    dimensions=(lhs_contracting=[0], rhs_contracting=[2], lhs_batching=[], rhs_batching=[]),
                ] %1 %0
                    %3:f64[3, 2, 5] = transpose [permutation=[2, 1, 0]] %2
                in (%3)
            "}
            .trim_end(),
        );

        // Shared labels that the output keeps are batching dimensions, in the order of the output.
        assert_eq!(
            stage("...ij,...jk->...ik", &[&[5, 2, 3], &[5, 3, 4]], EinsumOptions::new(), DataType::F64),
            indoc! {"
                lambda %0:f64[5, 2, 3], %1:f64[5, 3, 4] .
                let %2:f64[5, 2, 4] = dot [
                    dimensions=(lhs_contracting=[2], rhs_contracting=[1], lhs_batching=[0], rhs_batching=[0]),
                ] %0 %1
                in (%2)
            "}
            .trim_end(),
        );

        // A chain contracts along its path. The first result orders its labels by their appearance in its inputs,
        // which are `kl,jk->lj` and then `lj,ij->il`, exactly like the path that JAX documents for this einsum.
        assert_eq!(
            stage("ij,jk,kl->il", &[&[2, 3], &[3, 4], &[4, 2]], EinsumOptions::new(), DataType::F64),
            indoc! {"
                lambda %0:f64[2, 3], %1:f64[3, 4], %2:f64[4, 2] .
                let %3:f64[2, 3] = dot [
                    dimensions=(lhs_contracting=[0], rhs_contracting=[1], lhs_batching=[], rhs_batching=[]),
                ] %2 %1
                    %4:f64[2, 2] = dot [
                        dimensions=(lhs_contracting=[1], rhs_contracting=[1], lhs_batching=[], rhs_batching=[]),
                    ] %0 %3
                in (%4)
            "}
            .trim_end(),
        );

        // Labels that only one input contains are summed out of it, a repeated label is replaced by its diagonal,
        // and an axis of extent one is squeezed away before it is broadcast.
        assert_eq!(
            stage("ij,k->i", &[&[2, 3], &[4]], EinsumOptions::new(), DataType::F64),
            indoc! {"
                lambda %0:f64[2, 3], %1:f64[4] .
                let %2:f64[] = reduce [kind=sum, axes=[0]] %1
                    %3:f64[2] = reduce [kind=sum, axes=[1]] %0
                    %4:f64[2] = dot [
                        dimensions=(lhs_contracting=[], rhs_contracting=[], lhs_batching=[], rhs_batching=[]),
                    ] %3 %2
                in (%4)
            "}
            .trim_end(),
        );
        assert_eq!(
            stage("ii->", &[&[3, 3]], EinsumOptions::new(), DataType::F64),
            indoc! {"
                lambda %0:f64[3, 3] .
                let %1:i64[3, 1] = iota [type=i64[3, 1], dimension=0]
                    %2:f64[3] = gather [
                        dimensions=(offset=[], collapsed_slice=[0], start_index_map=[0], batching=[(1, 0)]),
                        slice_sizes=[1, 1],
                    ] %0 %1
                    %3:f64[] = reduce [kind=sum, axes=[0]] %2
                in (%3)
            "}
            .trim_end(),
        );
        assert_eq!(
            stage("iij,j->i", &[&[2, 2, 3], &[3]], EinsumOptions::new(), DataType::F64),
            indoc! {"
                lambda %0:f64[2, 2, 3], %1:f64[3] .
                let %2:i64[2, 3, 1] = iota [type=i64[2, 3, 1], dimension=0]
                    %3:f64[2, 3] = gather [
                        dimensions=(offset=[], collapsed_slice=[0], start_index_map=[0], batching=[(1, 0), (2, 1)]),
                        slice_sizes=[1, 1, 1],
                    ] %0 %2
                    %4:f64[2] = dot [
                        dimensions=(lhs_contracting=[1], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                    ] %3 %1
                in (%4)
            "}
            .trim_end(),
        );
        assert_eq!(
            stage("ij,ij->ij", &[&[2, 3], &[1, 3]], EinsumOptions::new(), DataType::F64),
            indoc! {"
                lambda %0:f64[2, 3], %1:f64[1, 3] .
                let %2:f64[3] = reshape [shape=[3]] %1
                    %3:f64[3, 2] = dot [
                        dimensions=(lhs_contracting=[], rhs_contracting=[], lhs_batching=[0], rhs_batching=[1]),
                    ] %2 %0
                    %4:f64[2, 3] = transpose [permutation=[1, 0]] %3
                in (%4)
            "}
            .trim_end(),
        );

        // The precision and the accumulation type reach every contraction. An earlier result at the accumulation
        // type is contracted with an input after converting the input, and sums convert to a wider type first.
        let options = EinsumOptions::new()
            .with_precision(DotAlgorithmPreset::BF16_BF16_F32)
            .with_accumulation_type(DataType::F32);
        assert_eq!(
            stage("ij,jk,kl->il", &[&[2, 3], &[3, 4], &[4, 2]], options.clone(), DataType::BF16),
            indoc! {"
                lambda %0:bf16[2, 3], %1:bf16[3, 4], %2:bf16[4, 2] .
                let %3:f32[2, 3] = dot [
                    dimensions=(lhs_contracting=[0], rhs_contracting=[1], lhs_batching=[], rhs_batching=[]),
                    precision=bf16_bf16_f32,
                    accumulation_type=f32,
                ] %2 %1
                    %4:f32[2, 3] = convert_element_type [data_type=f32] %0
                    %5:f32[2, 2] = dot [
                        dimensions=(lhs_contracting=[1], rhs_contracting=[1], lhs_batching=[], rhs_batching=[]),
                        precision=bf16_bf16_f32,
                        accumulation_type=f32,
                    ] %4 %3
                in (%5)
            "}
            .trim_end(),
        );
        assert_eq!(
            stage("ij->i", &[&[2, 3]], options.clone(), DataType::BF16),
            indoc! {"
                lambda %0:bf16[2, 3] .
                let %1:f32[2, 3] = convert_element_type [data_type=f32] %0
                    %2:f32[2] = reduce [kind=sum, axes=[1]] %1
                in (%2)
            "}
            .trim_end(),
        );
        assert_eq!(
            stage("ij->ji", &[&[2, 3]], options, DataType::BF16),
            indoc! {"
                lambda %0:bf16[2, 3] .
                let %1:bf16[3, 2] = transpose [permutation=[1, 0]] %0
                    %2:f32[3, 2] = convert_element_type [data_type=f32] %1
                in (%2)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_einsum_plan_execute_output_sharding() {
        // The last contraction receives the requested output sharding, in the order of its own axes when a
        // transpose follows it.
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("y", 2, MeshAxisType::Explicit).unwrap(),
        ])
        .unwrap();
        let sharding = |dimensions: Vec<ShardingDimension>| Sharding::new(mesh.clone(), dimensions).unwrap();
        let output_sharding = sharding(vec![
            ShardingDimension::sharded(["x"]),
            ShardingDimension::Replicated,
            ShardingDimension::sharded(["y"]),
        ]);
        let options = EinsumOptions::new().with_output_sharding(output_sharding.clone());
        let input_types =
            vec![ArrayType::new_static(DataType::F64, [2, 4, 6]), ArrayType::new_static(DataType::F64, [6, 4])];
        let specification = "ijk,kl->jil".parse::<EinsumSpecification>().unwrap();
        let plan = specification.plan(&input_types, &options).unwrap();
        assert_eq!(
            plan.output_type(),
            Ok(ArrayType::new_static(DataType::F64, [4, 2, 4]).with_sharding(output_sharding.clone()).unwrap()),
        );
        let (_, program) =
            ArrayContext::trace(|inputs: Vec<DomainTracer<ArrayContext>>| plan.execute(&inputs), input_types).unwrap();
        let dot_sharding = sharding(vec![
            ShardingDimension::sharded(["y"]),
            ShardingDimension::Replicated,
            ShardingDimension::sharded(["x"]),
        ]);
        assert_eq!(
            program.to_flat_program().to_string(),
            formatdoc! {"
                lambda %0:f64[2, 4, 6], %1:f64[6, 4] .
                let %2:f64[4, 2, 4][sharding={dot_sharding}] = dot [
                    dimensions=(lhs_contracting=[0], rhs_contracting=[2], lhs_batching=[], rhs_batching=[]),
                    output_sharding={dot_sharding},
                ] %1 %0
                    %3:f64[4, 2, 4][sharding={output_sharding}] = transpose [permutation=[2, 1, 0]] %2
                in (%3)
            "}
            .trim_end(),
        );

        // The sum that ends the reduction of one input receives the request as well, in the order of its own axes.
        let input_sharding = sharding(vec![
            ShardingDimension::sharded(["x"]),
            ShardingDimension::Replicated,
            ShardingDimension::sharded(["y"]),
        ]);
        let input_type = ArrayType::new_static(DataType::F64, [2, 4, 6]).with_sharding(input_sharding).unwrap();
        let output_sharding = sharding(vec![ShardingDimension::sharded(["y"]), ShardingDimension::sharded(["x"])]);
        let sum_sharding = sharding(vec![ShardingDimension::sharded(["x"]), ShardingDimension::sharded(["y"])]);
        let options = EinsumOptions::new().with_output_sharding(output_sharding.clone());
        let specification = "ijk->ki".parse::<EinsumSpecification>().unwrap();
        let plan = specification.plan(std::slice::from_ref(&input_type), &options).unwrap();
        assert_eq!(
            plan.output_type(),
            Ok(ArrayType::new_static(DataType::F64, [6, 2]).with_sharding(output_sharding.clone()).unwrap()),
        );
        let (_, program) = ArrayContext::trace(
            |inputs: Vec<DomainTracer<ArrayContext>>| plan.execute(&inputs),
            vec![input_type.clone()],
        )
        .unwrap();
        let sum_type = ArrayType::new_static(DataType::F64, [2, 6]).with_sharding(sum_sharding.clone()).unwrap();
        let output_type = ArrayType::new_static(DataType::F64, [6, 2]).with_sharding(output_sharding).unwrap();
        assert_eq!(
            program.to_flat_program().to_string(),
            formatdoc! {"
                lambda %0:{input_type} .
                let %1:{sum_type} = reduce [
                    kind=sum,
                    axes=[1],
                    output_sharding={sum_sharding},
                ] %0
                    %2:{output_type} = transpose [permutation=[1, 0]] %1
                in (%2)
            "}
            .trim_end(),
        );

        // An einsum of more than one step runs inside a switch of the explicit axes of the mesh to auto axes, like in
        // JAX, so the backend compiler places the results of its steps and the output is resharded to the request.
        // Explicit placement would reject the first contraction below, whose contracted axes are sharded alike.
        let columns = sharding(vec![ShardingDimension::Replicated, ShardingDimension::sharded(["x"])]);
        let rows = sharding(vec![ShardingDimension::sharded(["x"]), ShardingDimension::Replicated]);
        let replicated = sharding(vec![ShardingDimension::Replicated; 2]);
        let matrix = |sharding: &Sharding| ArrayType::new_static(DataType::F64, [4, 4]).with_sharding(sharding.clone());
        let input_types = vec![matrix(&columns).unwrap(), matrix(&rows).unwrap(), matrix(&replicated).unwrap()];
        let specification = "ij,jk,kl->il".parse::<EinsumSpecification>().unwrap();
        let unplaced = EinsumOptions::new().with_path_strategy(EinsumPathStrategy::Unoptimized);
        assert_eq!(
            specification.plan(&input_types, &unplaced).unwrap().output_type(),
            Err(ProgramError::Type(TypeError::invalid(
                "`dot` contracting dimensions are sharded, making the output sharding ambiguous; request an explicit \
                 output sharding (e.g., one with unreduced axes) to resolve it",
            ))),
        );
        let options = unplaced.with_output_sharding(replicated.clone());
        let plan = specification.plan(&input_types, &options).unwrap();
        let (output_type, program) =
            ArrayContext::trace(|inputs: Vec<DomainTracer<ArrayContext>>| plan.execute(&inputs), input_types.clone())
                .unwrap();
        assert_eq!(output_type, matrix(&replicated).unwrap());
        assert_eq!(plan.output_type(), Ok(output_type));
        let switched = "{mesh<['x'=2:auto, 'y'=2:auto]>, [{}, {}]}";
        assert_eq!(
            program.to_flat_program().to_string(),
            formatdoc! {"
                lambda %0:f64[4, 4][sharding={columns}], %1:f64[4, 4][sharding={rows}], \
                %2:f64[4, 4][sharding={replicated}] .
                let %3:f64[4, 4][sharding={switched}] = reshard [sharding={switched}] %0
                    %4:f64[4, 4][sharding={switched}] = reshard [sharding={switched}] %1
                    %5:f64[4, 4][sharding={switched}] = reshard [sharding={switched}] %2
                    %6:f64[4, 4][sharding={switched}] = dot [
                        dimensions=(lhs_contracting=[0], rhs_contracting=[1], lhs_batching=[], rhs_batching=[]),
                    ] %4 %3
                    %7:f64[4, 4][sharding={switched}] = dot [
                        dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                    ] %6 %5
                    %8:f64[4, 4][sharding={replicated}] = reshard [sharding={replicated}] %7
                in (%8)
            "}
            .trim_end(),
        );
        let inputs = [reference_input(0, &[4, 4]), reference_input(1, &[4, 4]), reference_input(2, &[4, 4])];
        let placed = [
            inputs[0].reshard(&columns).unwrap(),
            inputs[1].reshard(&rows).unwrap(),
            inputs[2].reshard(&replicated).unwrap(),
        ];
        let expected = Array::einsum("ij,jk,kl->il", inputs.iter()).unwrap();
        assert_eq!(
            program.interpret(placed.to_vec()).unwrap().elements::<f64>().unwrap(),
            expected.elements::<f64>().unwrap(),
        );

        // A mesh without explicit axes has nothing to switch, so the last contraction of a plan of more than one step
        // receives the request then, and it rejects a request that shards an axis along an auto mesh axis.
        let auto_mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap(),
            MeshAxis::new("y", 2, MeshAxisType::Auto).unwrap(),
        ])
        .unwrap();
        let auto_replicated = Sharding::replicated(auto_mesh.clone(), 2);
        let unplaced_types = vec![ArrayType::new_static(DataType::F64, [4, 4]); 3];
        let options = EinsumOptions::new().with_output_sharding(auto_replicated.clone());
        let plan = specification.plan(&unplaced_types, &options).unwrap();
        let (output_type, program) = ArrayContext::trace(
            |inputs: Vec<DomainTracer<ArrayContext>>| plan.execute(&inputs),
            unplaced_types.clone(),
        )
        .unwrap();
        assert_eq!(
            output_type,
            ArrayType::new_static(DataType::F64, [4, 4]).with_sharding(auto_replicated.clone()).unwrap(),
        );
        assert_eq!(plan.output_type(), Ok(output_type));
        assert_eq!(
            program.to_flat_program().to_string(),
            formatdoc! {"
                lambda %0:f64[4, 4], %1:f64[4, 4], %2:f64[4, 4] .
                let %3:f64[4, 4] = dot [
                    dimensions=(lhs_contracting=[0], rhs_contracting=[1], lhs_batching=[], rhs_batching=[]),
                ] %1 %0
                    %4:f64[4, 4][sharding={auto_replicated}] = dot [
                        dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                        output_sharding={auto_replicated},
                    ] %3 %2
                in (%4)
            "}
            .trim_end(),
        );
        let auto_sharded =
            Sharding::new(auto_mesh, vec![ShardingDimension::sharded(["x"]), ShardingDimension::Replicated]).unwrap();
        let options = EinsumOptions::new().with_output_sharding(auto_sharded);
        assert_eq!(
            specification.plan(&unplaced_types, &options).unwrap().output_type(),
            Err(ProgramError::Type(TypeError::invalid("`dot` output sharding cannot reference auto mesh axes"))),
        );

        // A last step that ends with neither a contraction nor a sum has no operation that takes the request, so
        // its result is resharded to it. That covers a transpose, an einsum that returns its input, and a diagonal
        // that is kept, for which JAX accepts the request as well.
        let input_type = ArrayType::new_static(DataType::F64, [4, 4]).with_sharding(replicated.clone()).unwrap();
        let matrix_sharding = sharding(vec![ShardingDimension::sharded(["y"]), ShardingDimension::sharded(["x"])]);
        let vector_sharding = sharding(vec![ShardingDimension::sharded(["x"])]);
        let diagonal_sharding = sharding(vec![ShardingDimension::Replicated]);
        let stage = |subscripts: &str, output_sharding: &Sharding| {
            let options = EinsumOptions::new().with_output_sharding(output_sharding.clone());
            let specification = subscripts.parse::<EinsumSpecification>().unwrap();
            let plan = specification.plan(std::slice::from_ref(&input_type), &options).unwrap();
            let (_, program) = ArrayContext::trace(
                |inputs: Vec<DomainTracer<ArrayContext>>| plan.execute(&inputs),
                vec![input_type.clone()],
            )
            .unwrap();
            (plan.output_type(), program.to_flat_program().to_string())
        };
        let sharded_matrix_type =
            ArrayType::new_static(DataType::F64, [4, 4]).with_sharding(matrix_sharding.clone()).unwrap();
        assert_eq!(
            stage("ij->ji", &matrix_sharding),
            (
                Ok(sharded_matrix_type.clone()),
                formatdoc! {"
                    lambda %0:f64[4, 4][sharding={replicated}] .
                    let %1:f64[4, 4][sharding={replicated}] = transpose [permutation=[1, 0]] %0
                        %2:f64[4, 4][sharding={matrix_sharding}] = reshard [sharding={matrix_sharding}] %1
                    in (%2)
                "}
                .trim_end()
                .to_string(),
            ),
        );
        assert_eq!(
            stage("ij->ij", &matrix_sharding),
            (
                Ok(sharded_matrix_type),
                formatdoc! {"
                    lambda %0:f64[4, 4][sharding={replicated}] .
                    let %1:f64[4, 4][sharding={matrix_sharding}] = reshard [sharding={matrix_sharding}] %0
                    in (%1)
                "}
                .trim_end()
                .to_string(),
            ),
        );
        assert_eq!(
            stage("ii->i", &vector_sharding),
            (
                Ok(ArrayType::new_static(DataType::F64, [4]).with_sharding(vector_sharding.clone()).unwrap()),
                formatdoc! {"
                    lambda %0:f64[4, 4][sharding={replicated}] .
                    let %1:i64[4, 1] = iota [type=i64[4, 1], dimension=0]
                        %2:f64[4][sharding={diagonal_sharding}] = gather [
                            dimensions=(offset=[], collapsed_slice=[0], start_index_map=[0], batching=[(1, 0)]),
                            slice_sizes=[1, 1],
                        ] %0 %1
                        %3:f64[4][sharding={vector_sharding}] = reshard [sharding={vector_sharding}] %2
                    in (%3)
                "}
                .trim_end()
                .to_string(),
            ),
        );
    }

    #[test]
    fn test_einsum_plan_execute_with() {
        // The custom contraction receives every pairwise contraction of the plan with its dimension numbers.
        let specification = "ij,jk,kl->il".parse::<EinsumSpecification>().unwrap();
        let inputs = [reference_input(0, &[2, 3]), reference_input(1, &[3, 4]), reference_input(2, &[4, 2])];
        let input_types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
        let plan = specification.plan(&input_types, &EinsumOptions::new()).unwrap();
        let mut contractions = Vec::new();
        assert_eq!(
            plan.execute_with(&inputs, |lhs: &Array, rhs: &Array, dimensions, output_sharding| {
                contractions.push((dimensions.clone(), output_sharding.cloned()));
                lhs.dot(rhs, dimensions)
            }),
            plan.execute(&inputs),
        );
        assert_eq!(
            contractions,
            vec![
                (DotDimensionNumbers::new(vec![0], vec![1], vec![], vec![]), None),
                (DotDimensionNumbers::new(vec![1], vec![1], vec![], vec![]), None),
            ],
        );

        // The last contraction receives a requested output sharding when the plan gives the request to its last
        // operation. A plan of more than one step over a mesh with explicit axes runs inside a switch of those axes
        // to auto axes instead, so no contraction receives a sharding and the output is resharded to the request.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding =
            Sharding::new(mesh, vec![ShardingDimension::sharded(["x"]), ShardingDimension::Replicated]).unwrap();
        let options = EinsumOptions::new().with_output_sharding(sharding.clone());
        let product = "ij,jk->ik".parse::<EinsumSpecification>().unwrap().plan(&input_types[..2], &options).unwrap();
        let mut product_shardings = Vec::new();
        let product_output = product
            .execute_with(&inputs[..2], |lhs: &Array, rhs: &Array, dimensions, output_sharding| {
                product_shardings.push(output_sharding.cloned());
                lhs.dot_with_configuration(rhs, dimensions, DotPrecision::default(), None, output_sharding)
            })
            .unwrap();
        assert_eq!(product_shardings, vec![Some(sharding.clone())]);
        assert_eq!(product_output.r#type().sharding(), Some(&sharding));
        let chain = specification.plan(&input_types, &options).unwrap();
        let mut chain_shardings = Vec::new();
        let chain_output = chain
            .execute_with(&inputs, |lhs: &Array, rhs: &Array, dimensions, output_sharding| {
                chain_shardings.push(output_sharding.cloned());
                lhs.dot_with_configuration(rhs, dimensions, DotPrecision::default(), None, output_sharding)
            })
            .unwrap();
        assert_eq!(chain_shardings, vec![None, None]);
        assert_eq!(chain_output.r#type().sharding(), Some(&sharding));

        // A contraction that quantizes its inputs first changes the result of every pairwise step. Here each input
        // of a contraction is rounded to `bf16`, whose eight significand bits round `257` to `256`.
        let lhs = Array::matrix(1, 2, vec![257.0, 1.0]).unwrap();
        let rhs = Array::matrix(2, 1, vec![1.0, 257.0]).unwrap();
        let input_types = vec![lhs.r#type().into_owned(), rhs.r#type().into_owned()];
        let plan = "ij,jk->ik"
            .parse::<EinsumSpecification>()
            .unwrap()
            .plan(&input_types, &EinsumOptions::new())
            .unwrap();
        let quantized = plan.execute_with(&[lhs.clone(), rhs.clone()], |lhs: &Array, rhs: &Array, dimensions, _| {
            let lhs = lhs.convert_element_type(DataType::BF16)?;
            let rhs = rhs.convert_element_type(DataType::BF16)?;
            lhs.dot_with_accumulation_type(&rhs, dimensions, DataType::F64)
        });
        assert_eq!(plan.execute(&[lhs, rhs]), Ok(Array::matrix(1, 1, vec![514.0]).unwrap()));
        assert_eq!(quantized, Ok(Array::matrix(1, 1, vec![512.0]).unwrap()));
    }

    #[test]
    fn test_einsum() {
        // Labels are not limited to letters. JAX computes the same value for each of these subscripts.
        let lhs = Array::vector(vec![2i64, 3]).unwrap();
        let rhs = Array::vector(vec![4i64, 5]).unwrap();
        for subscripts in ["0,0->", "_,_->", "😀,😀->", "0,0"] {
            assert_eq!(Array::einsum(subscripts, [&lhs, &rhs]), Ok(Array::scalar(23i64).unwrap()), "{subscripts}");
        }

        // These results were recorded from `numpy.einsum` for the inputs that `reference_input` creates. The first
        // table covers every kind of step, and the second one is a seeded random corpus of one to nine inputs with
        // repeated labels and implicit outputs.
        let picked: &[(&str, &[&[usize]], &[usize], &[f64])] = &[
            ("ij,jk->ik", &[&[2, 3], &[3, 2]], &[2, 2], &[8.0, -1.0, -15.0, 2.0]),
            ("ij,jk", &[&[2, 3], &[3, 2]], &[2, 2], &[8.0, -1.0, -15.0, 2.0]),
            ("i,i->", &[&[3], &[3]], &[], &[12.0]),
            ("i,j->ij", &[&[2], &[3]], &[2, 3], &[9.0, 0.0, -9.0, 3.0, 0.0, -3.0]),
            ("ii->i", &[&[3, 3]], &[3], &[-3.0, -2.0, -1.0]),
            ("ii", &[&[3, 3]], &[], &[-6.0]),
            ("ij->ji", &[&[2, 3]], &[3, 2], &[-3.0, 3.0, -1.0, -2.0, 1.0, 0.0]),
            ("ij->", &[&[2, 3]], &[], &[-2.0]),
            ("ij->j", &[&[2, 3]], &[3], &[0.0, -3.0, 1.0]),
            (
                "ijk->kji",
                &[&[2, 3, 2]],
                &[2, 3, 2],
                &[-3.0, 2.0, 1.0, -1.0, -2.0, 3.0, -1.0, -3.0, 3.0, 1.0, 0.0, -2.0],
            ),
            (
                "...ij,...jk->...ik",
                &[&[2, 2, 3], &[2, 3, 2]],
                &[2, 2, 2],
                &[8.0, -1.0, -15.0, 2.0, 3.0, -17.0, 3.0, 2.0],
            ),
            ("...ij,jk", &[&[2, 2, 3], &[3, 2]], &[2, 2, 2], &[8.0, -1.0, -15.0, 2.0, -17.0, 5.0, 2.0, 1.0]),
            ("...,...->...", &[&[2, 3], &[3]], &[2, 3], &[9.0, 0.0, 3.0, -9.0, 0.0, 0.0]),
            ("bij,bjk->bik", &[&[2, 2, 3], &[2, 3, 2]], &[2, 2, 2], &[8.0, -1.0, -15.0, 2.0, 3.0, -17.0, 3.0, 2.0]),
            ("ij,jk,kl->il", &[&[2, 3], &[3, 4], &[4, 2]], &[2, 2], &[-20.0, -40.0, 24.0, 7.0]),
            ("ijk,kl->ijl", &[&[2, 2, 3], &[3, 2]], &[2, 2, 2], &[8.0, -1.0, -15.0, 2.0, -17.0, 5.0, 2.0, 1.0]),
            ("ii,ij->j", &[&[2, 2], &[2, 3]], &[3], &[6.0, 6.0, -15.0]),
            ("iij->ij", &[&[2, 2, 3]], &[2, 3], &[-3.0, -1.0, 1.0, 1.0, 3.0, -2.0]),
            ("iij->j", &[&[2, 2, 3]], &[3], &[-2.0, 2.0, -1.0]),
            ("iji->j", &[&[2, 3, 2]], &[3], &[-6.0, 2.0, -4.0]),
            ("iii->i", &[&[2, 2, 2]], &[2], &[-3.0, -3.0]),
            ("iii", &[&[2, 2, 2]], &[], &[-6.0]),
            ("ij,ij->ij", &[&[2, 3], &[1, 3]], &[2, 3], &[9.0, 0.0, 3.0, -9.0, 0.0, 0.0]),
            ("ij,ij->i", &[&[2, 3], &[1, 3]], &[2], &[12.0, -9.0]),
            ("ij,jk->ik", &[&[2, 1], &[3, 2]], &[2, 2], &[-6.0, 9.0, -2.0, 3.0]),
            ("i,ij,j->", &[&[2], &[2, 3], &[3]], &[], &[-18.0]),
            (
                "ba,Ab",
                &[&[2, 3], &[4, 2]],
                &[4, 3],
                &[9.0, 3.0, -3.0, -12.0, -1.0, 3.0, -12.0, 2.0, 2.0, -12.0, 5.0, 1.0],
            ),
            ("ij,ji", &[&[2, 3], &[3, 2]], &[], &[10.0]),
            ("i,i,i->i", &[&[3], &[3], &[3]], &[3], &[-27.0, 0.0, -6.0]),
            (",i->i", &[&[], &[3]], &[3], &[9.0, 0.0, -9.0]),
            ("ab,cd->abcd", &[&[2, 2], &[1, 2]], &[2, 2, 1, 2], &[9.0, 0.0, 3.0, 0.0, -3.0, 0.0, -9.0, 0.0]),
            ("ab,bc,cd,de->ae", &[&[2, 3], &[3, 2], &[2, 3], &[3, 2]], &[2, 2], &[21.0, -89.0, -39.0, 168.0]),
            ("ab,ab,bc->c", &[&[2, 3], &[2, 3], &[3, 2]], &[2], &[-13.0, 7.0]),
            ("abc,cd,db->a", &[&[2, 3, 2], &[2, 3], &[3, 3]], &[2], &[-55.0, 27.0]),
        ];
        let random: &[(&str, &[&[usize]], &[usize], &[f64])] = &[
            ("bcd", &[&[2, 3, 2]], &[2, 3, 2], &[-3.0, -1.0, 1.0, 3.0, -2.0, 0.0, 2.0, -3.0, -1.0, 1.0, 3.0, -2.0]),
            ("dcb->cb", &[&[3, 2, 2]], &[2, 2], &[-6.0, 0.0, 6.0, -2.0]),
            ("b->b", &[&[2]], &[2], &[-3.0, -1.0]),
            ("dbeb->e", &[&[3, 2, 2, 2]], &[2], &[-4.0, -1.0]),
            (
                "bed,c->bed",
                &[&[3, 3, 2], &[3]],
                &[3, 3, 2],
                &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ),
            (
                "ad,aba->dab",
                &[&[2, 3], &[2, 2, 2]],
                &[3, 2, 2],
                &[9.0, -9.0, -6.0, -9.0, 3.0, -3.0, 4.0, 6.0, -3.0, 3.0, 0.0, 0.0],
            ),
            ("aa,e", &[&[2, 2], &[3]], &[3], &[0.0, 0.0, 0.0]),
            ("ccb,dee->c", &[&[3, 3, 2], &[3, 2, 2]], &[3], &[12.0, 0.0, -12.0]),
            ("ee,b->", &[&[3, 3], &[2]], &[], &[18.0]),
            ("cc,dca->", &[&[2, 2], &[3, 2, 2]], &[], &[3.0]),
            ("d,dcb,a->", &[&[2], &[2, 3, 2], &[2]], &[], &[-2.0]),
            (
                "bc,cde,acb->ecd",
                &[&[3, 3], &[3, 2, 2], &[3, 3, 3]],
                &[2, 3, 2],
                &[-90.0, 90.0, 8.0, 4.0, 0.0, 3.0, 0.0, -30.0, -8.0, -12.0, -9.0, -6.0],
            ),
            (
                "cdaa,ad,ac->dc",
                &[&[3, 3, 3, 3], &[3, 3], &[3, 3]],
                &[3, 3],
                &[-23.0, 6.0, -1.0, 8.0, 9.0, -9.0, 22.0, 3.0, -18.0],
            ),
            (
                "a,dc,ae->acd",
                &[&[3], &[3, 2], &[3, 3]],
                &[3, 2, 3],
                &[
                    -36.0, 36.0, 24.0, 0.0, -12.0, -24.0, 12.0, -12.0, -8.0, 0.0, 4.0, 8.0, 6.0, -6.0, -4.0, 0.0, 2.0,
                    4.0,
                ],
            ),
            (
                "edb,ee,d->bde",
                &[&[3, 3, 2], &[3, 3], &[3]],
                &[2, 3, 3],
                &[
                    -27.0, -12.0, 0.0, -3.0, -2.0, 0.0, -12.0, -12.0, 0.0, -9.0, 18.0, 0.0, -9.0, 2.0, 0.0, 0.0, 8.0,
                    0.0,
                ],
            ),
            ("eddc,bd,ace", &[&[2, 3, 3, 3], &[2, 3], &[3, 3, 2]], &[3, 2], &[-21.0, 11.0, -33.0, 16.0, 81.0, -7.0]),
            ("abcc,dcee,abb,be", &[&[3, 3, 2, 2], &[2, 2, 2, 2], &[3, 3, 3], &[3, 2]], &[2], &[187.0, 22.0]),
            (
                "cda,ac,ddea,d->ecd",
                &[&[2, 3, 2], &[2, 2], &[3, 3, 3, 2], &[3]],
                &[3, 2, 3],
                &[
                    90.0, -30.0, 0.0, -9.0, 2.0, 0.0, 72.0, -18.0, 0.0, -18.0, 0.0, 0.0, 54.0, 36.0, 0.0, -27.0, -2.0,
                    0.0,
                ],
            ),
            ("adae,cab,ed,cd->e", &[&[2, 3, 2, 2], &[3, 2, 3], &[2, 3], &[3, 3]], &[2], &[-15.0, -8.0]),
            ("dce,db,ddc,bc->e", &[&[3, 3, 3], &[3, 2], &[3, 3, 3], &[2, 3]], &[3], &[23.0, -11.0, 18.0]),
            (
                "b,aabd,cb,be,aa->dec",
                &[&[2], &[2, 2, 2, 3], &[3, 2], &[2, 3], &[2, 2]],
                &[3, 3, 3],
                &[
                    -297.0, -198.0, -99.0, 198.0, 132.0, 66.0, 0.0, 0.0, 0.0, 42.0, 12.0, -18.0, -18.0, 12.0, 42.0,
                    6.0, 12.0, 18.0, 234.0, 180.0, 126.0, -171.0, -150.0, -129.0, -9.0, -18.0, -27.0,
                ],
            ),
            (
                "ee,caa,d,db,ee->dba",
                &[&[3, 3], &[2, 3, 3], &[2], &[2, 2], &[3, 3]],
                &[2, 2, 3],
                &[0.0, 162.0, -54.0, 0.0, -108.0, 36.0, 0.0, 0.0, 0.0, 0.0, -36.0, 12.0],
            ),
            (
                "dd,cad,adb,bd,deb->bac",
                &[&[3, 3], &[2, 2, 3], &[2, 3, 2], &[2, 3], &[3, 3, 2]],
                &[2, 2, 2],
                &[-81.0, -21.0, -16.0, 8.0, -72.0, -18.0, 26.0, -146.0],
            ),
            (
                "e,dd,dd,ca,bc->ace",
                &[&[3], &[3, 3], &[3, 3], &[2, 2], &[3, 2]],
                &[2, 2, 3],
                &[-63.0, -21.0, 21.0, 0.0, 0.0, 0.0, 42.0, 14.0, -14.0, 126.0, 42.0, -42.0],
            ),
            (
                "bdbc,ab,aba,deec,cab,dd",
                &[&[2, 2, 2, 3], &[2, 2], &[2, 2, 2], &[2, 2, 2, 3], &[3, 2, 2], &[2, 2]],
                &[],
                &[-783.0],
            ),
            ("ba,a,aeb,d,dca,bca->", &[&[2, 3], &[3], &[3, 2, 2], &[3], &[3, 3, 3], &[2, 3, 3]], &[], &[4752.0]),
            (
                "c,ed,e,cea,e,cde,adb->ea",
                &[&[2], &[3, 2], &[3], &[2, 3, 3], &[3], &[2, 2, 3], &[3, 2, 3]],
                &[3, 3],
                &[-4374.0, 648.0, -486.0, 945.0, -432.0, 0.0, -216.0, -432.0, -480.0],
            ),
            (
                "aee,adae,a,cdd,d,bac,eb->d",
                &[&[3, 2, 2], &[3, 3, 3, 2], &[3], &[2, 3, 3], &[3], &[2, 3, 2], &[2, 2]],
                &[3],
                &[-4104.0, 1818.0, 0.0],
            ),
            (
                "b,ddc,cea,be,b,b,ae,ac,adba->ebd",
                &[&[2], &[3, 3, 3], &[3, 3, 3], &[2, 3], &[2], &[2], &[3, 3], &[3, 3], &[3, 3, 2, 3]],
                &[3, 2, 3],
                &[
                    -24786.0, 11178.0, -1458.0, 972.0, -918.0, -1080.0, 0.0, -3078.0, -1134.0, 1458.0, -4860.0,
                    -1215.0, 0.0, 0.0, 0.0, 324.0, -1035.0, 594.0,
                ],
            ),
            (
                "bce,e,beea,e,bb,c,aa,da,bae->d",
                &[&[2, 2, 3], &[3], &[2, 3, 3, 3], &[3], &[2, 2], &[2], &[3, 3], &[2, 3], &[2, 3, 3]],
                &[2],
                &[486.0, 972.0],
            ),
        ];
        for (subscripts, shapes, shape, values) in picked.iter().chain(random) {
            let inputs =
                shapes.iter().enumerate().map(|(index, shape)| reference_input(index, shape)).collect::<Vec<_>>();
            let expected = Array::from_elements(ArrayType::new_static(DataType::F64, shape.to_vec()), values).unwrap();
            assert_eq!(Array::einsum(subscripts, inputs.iter()), Ok(expected), "{subscripts}");
        }

        // Invalid subscripts are rejected.
        assert_eq!(
            Array::einsum("ij->jj", [&reference_input(0, &[2, 3])]),
            Err(ProgramError::Type(TypeError::invalid("`einsum` output label `j` appears more than once"))),
        );
    }

    #[test]
    fn test_einsum_boolean() {
        // Boolean inputs contract to the disjunction of the conjunctions of their paired elements, and their sums
        // are disjunctions, like in JAX.
        let lhs = Array::matrix(2, 2, vec![true, false, false, false]).unwrap();
        let rhs = Array::matrix(2, 2, vec![false, true, true, true]).unwrap();
        let (first, second) = (Array::vector(vec![true, false]).unwrap(), Array::vector(vec![false, true]).unwrap());
        assert_eq!(
            Array::einsum("ij,jk->ik", [&lhs, &rhs]),
            Ok(Array::matrix(2, 2, vec![false, true, false, false]).unwrap()),
        );
        assert_eq!(Array::einsum("ij->i", [&lhs]), Ok(Array::vector(vec![true, false]).unwrap()));
        assert_eq!(Array::einsum("ij->", [&rhs]), Ok(Array::scalar(true).unwrap()));
        assert_eq!(Array::einsum("ii->", [&lhs]), Ok(Array::scalar(true).unwrap()));
        assert_eq!(Array::einsum("ii->i", [&rhs]), Ok(Array::vector(vec![false, true]).unwrap()));
        assert_eq!(
            Array::einsum("i,j->ij", [&first, &second]),
            Ok(Array::matrix(2, 2, vec![false, true, false, false]).unwrap()),
        );
        assert_eq!(Array::einsum("i,i->", [&first, &second]), Ok(Array::scalar(false).unwrap()));
        assert_eq!(Array::einsum("i,i->", [&first, &first]), Ok(Array::scalar(true).unwrap()));
        assert_eq!(
            Array::einsum("ij,jk,kl->il", [&rhs, &lhs, &rhs]),
            Ok(Array::matrix(2, 2, vec![false, false, false, true]).unwrap()),
        );
        let ones = Array::from_elements(ArrayType::new_static(DataType::Boolean, [2, 2, 3]), &[true; 12]).unwrap();
        assert_eq!(Array::einsum("iij->j", [&ones]), Ok(Array::vector(vec![true, true, true]).unwrap()));

        // The staged program holds disjunctions for the sums and a `dot` of the Boolean values.
        let (_, program) = ArrayContext::trace(
            |inputs: Vec<DomainTracer<ArrayContext>>| Einsum::einsum("ij,k->i", inputs.iter()),
            vec![ArrayType::new_static(DataType::Boolean, [2, 2]), ArrayType::new_static(DataType::Boolean, [3])],
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:bool[2, 2], %1:bool[3] .
                let %2:bool[] = reduce [kind=any, axes=[0]] %1
                    %3:bool[2] = reduce [kind=any, axes=[1]] %0
                    %4:bool[2] = dot [
                        dimensions=(lhs_contracting=[], rhs_contracting=[], lhs_batching=[], rhs_batching=[]),
                    ] %3 %2
                in (%4)
            "}
            .trim_end(),
        );
        assert_eq!(
            program.interpret(vec![lhs, Array::vector(vec![true, false, false]).unwrap()]),
            Ok(Array::vector(vec![true, false]).unwrap()),
        );
    }

    #[test]
    fn test_einsum_promotion() {
        // Inputs of different element types are promoted to their common type, like the inputs of the elementwise
        // operations and of `jax.numpy.einsum` are.
        let integers = Array::vector(vec![1i32, 2]).unwrap();
        let floats = Array::vector(vec![1.5f32, 2.5]).unwrap();
        let halves = Array::vector(vec![f16::from_f32(1.0), f16::from_f32(2.0)]).unwrap();
        let mask = Array::vector(vec![true, false]).unwrap();
        assert_eq!(Array::einsum("i,i->", [&integers, &floats]), Ok(Array::scalar(6.5f32).unwrap()));
        assert_eq!(Array::einsum("i,i->", [&floats, &integers]), Ok(Array::scalar(6.5f32).unwrap()));
        assert_eq!(Array::einsum("i,i->", [&floats, &halves]), Ok(Array::scalar(6.5f32).unwrap()));
        assert_eq!(Array::einsum("i,i->i", [&mask, &floats]), Ok(Array::vector(vec![1.5f32, 0.0]).unwrap()));
        assert_eq!(Array::einsum("i,i->i", [&integers, &floats]), integers.mul(&floats));

        // Sums and repeated labels of an input are converted like in JAX, and inputs of one element type among
        // inputs of other types are contracted at the promoted type.
        let matrix = Array::matrix(2, 2, vec![1i32, 2, 3, 4]).unwrap();
        assert_eq!(Array::einsum("ij,k->k", [&matrix, &floats]), Ok(Array::vector(vec![15.0f32, 25.0]).unwrap()));
        assert_eq!(Array::einsum("ii,i->", [&matrix, &floats]), Ok(Array::scalar(11.5f32).unwrap()));
        assert_eq!(
            Array::einsum("ij,jk,k->i", [&matrix, &matrix, &floats]),
            Ok(Array::vector(vec![35.5f32, 77.5]).unwrap()),
        );

        // The staged program converts the inputs before it contracts them.
        let input_types = vec![ArrayType::new_static(DataType::I32, [2]), ArrayType::new_static(DataType::F32, [2])];
        let (_, program) = ArrayContext::trace(
            |inputs: Vec<DomainTracer<ArrayContext>>| Einsum::einsum("i,i->", inputs.iter()),
            input_types.clone(),
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:i32[2], %1:f32[2] .
                let %2:f32[2] = convert_element_type [data_type=f32] %0
                    %3:f32[] = dot [
                        dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                        accumulation_type=f32,
                    ] %2 %1
                in (%3)
            "}
            .trim_end(),
        );
        let plan = "i,i->".parse::<EinsumSpecification>().unwrap().plan(&input_types, &EinsumOptions::new()).unwrap();
        assert_eq!(plan.output_type(), Ok(ArrayType::scalar(DataType::F32)));
        assert_eq!(plan.infer().unwrap().1, program.instructions().len());

        // A composite promotes its inputs like the capability does.
        let function = einsum::<ArrayContext>("i,j,j->i").unwrap();
        assert_eq!(
            function.call(vec![integers.clone(), floats.clone(), integers.clone()]),
            Ok(Array::vector(vec![6.5f32, 13.0]).unwrap()),
        );

        // A custom contraction receives inputs of different element types as they are.
        let mut received = Vec::new();
        let contracted = plan.execute_with(&[integers.clone(), floats.clone()], |lhs, rhs, dimensions, _| {
            received.push((lhs.r#type().data_type(), rhs.r#type().data_type()));
            lhs.convert_element_type(DataType::F32)?.dot(rhs, dimensions)
        });
        assert_eq!(contracted, Ok(Array::scalar(6.5f32).unwrap()));
        assert_eq!(received, vec![(DataType::I32, DataType::F32)]);
    }

    #[test]
    fn test_einsum_dynamic_extents() {
        // A repeated label of an input with a dynamic extent is the sum of the elements on its diagonal, like in JAX,
        // which also covers a dynamic extent of the repeated label itself.
        let trace = |subscripts: &str, input_types: Vec<ArrayType>| {
            ArrayContext::trace(
                |inputs: Vec<DomainTracer<ArrayContext>>| Einsum::einsum(subscripts, inputs.iter()),
                input_types,
            )
            .unwrap()
        };
        let dynamic_extent = Dimension::Dynamic(DimensionVariable::new("n", DimensionBounds::new(1, Some(8)).unwrap()));
        let batched_type = ArrayType::new(DataType::F64, Shape::new(vec![dynamic_extent.clone(), 2.into(), 2.into()]));
        let (_, program) = trace("bii->bi", vec![batched_type.clone()]);
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[n, 2, 2] .
                let %1:i64[n, 2, 2] = iota_like [dimension=2, data_type=i64] %0
                    %2:i64[n, 2, 2] = iota_like [dimension=1, data_type=i64] %0
                    %3:bool[n, 2, 2] = compare [direction=Equal] %1 %2
                    %4:f64[n, 2, 2] = zero_like %0
                    %5:f64[n, 2, 2] = select %3 %0 %4
                    %6:f64[n, 2] = reduce [kind=sum, axes=[1]] %5
                in (%6)
            "}
            .trim_end(),
        );
        let batched = reference_input(0, &[3, 2, 2]);
        assert_eq!(program.interpret(vec![batched.clone()]), Array::einsum("bii->bi", [&batched]));
        let plan = "bii->bi"
            .parse::<EinsumSpecification>()
            .unwrap()
            .plan(&[batched_type], &EinsumOptions::new())
            .unwrap();
        assert_eq!(
            plan.output_type(),
            Ok(ArrayType::new(DataType::F64, Shape::new(vec![dynamic_extent.clone(), 2.into()]))),
        );
        assert_eq!(plan.infer().unwrap().1, program.instructions().len());
        let square_type =
            ArrayType::new(DataType::F64, Shape::new(vec![dynamic_extent.clone(), dynamic_extent.clone(), 3.into()]));
        let (_, program) = trace("iij->j", vec![square_type]);
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[n, n, 3] .
                let %1:i64[n, n, 3] = iota_like [dimension=1, data_type=i64] %0
                    %2:i64[n, n, 3] = iota_like [dimension=0, data_type=i64] %0
                    %3:bool[n, n, 3] = compare [direction=Equal] %1 %2
                    %4:f64[n, n, 3] = zero_like %0
                    %5:f64[n, n, 3] = select %3 %0 %4
                    %6:f64[n, 3] = reduce [kind=sum, axes=[0]] %5
                    %7:f64[3] = reduce [kind=sum, axes=[0]] %6
                in (%7)
            "}
            .trim_end(),
        );
        let square = reference_input(0, &[2, 2, 3]);
        assert_eq!(program.interpret(vec![square.clone()]), Array::einsum("iij->j", [&square]));

        // The sum also covers diagonals that are or may be empty, which a gather cannot read.
        let possibly_empty_extent =
            Dimension::Dynamic(DimensionVariable::new("m", DimensionBounds::new(0, Some(8)).unwrap()));
        let empty_type =
            ArrayType::new(DataType::F64, Shape::new(vec![possibly_empty_extent.clone(), 0.into(), 0.into()]));
        let (output_type, program) = trace("bii->bi", vec![empty_type]);
        assert_eq!(
            output_type,
            ArrayType::new(DataType::F64, Shape::new(vec![possibly_empty_extent.clone(), 0.into()])),
        );
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[m, 0, 0] .
                let %1:i64[m, 0, 0] = iota_like [dimension=2, data_type=i64] %0
                    %2:i64[m, 0, 0] = iota_like [dimension=1, data_type=i64] %0
                    %3:bool[m, 0, 0] = compare [direction=Equal] %1 %2
                    %4:f64[m, 0, 0] = zero_like %0
                    %5:f64[m, 0, 0] = select %3 %0 %4
                    %6:f64[m, 0] = reduce [kind=sum, axes=[1]] %5
                in (%6)
            "}
            .trim_end(),
        );
        assert_eq!(program.interpret(vec![reference_input(0, &[3, 0, 0])]), Ok(reference_input(0, &[3, 0])));
        let possibly_empty_type =
            ArrayType::new(DataType::F64, Shape::new(vec![possibly_empty_extent.clone(), possibly_empty_extent]));
        let (_, program) = trace("ii->i", vec![possibly_empty_type]);
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[m, m] .
                let %1:i64[m, m] = iota_like [dimension=1, data_type=i64] %0
                    %2:i64[m, m] = iota_like [dimension=0, data_type=i64] %0
                    %3:bool[m, m] = compare [direction=Equal] %1 %2
                    %4:f64[m, m] = zero_like %0
                    %5:f64[m, m] = select %3 %0 %4
                    %6:f64[m] = reduce [kind=sum, axes=[0]] %5
                in (%6)
            "}
            .trim_end(),
        );
        let empty_square = reference_input(0, &[0, 0]);
        assert_eq!(program.interpret(vec![empty_square.clone()]), Array::einsum("ii->i", [&empty_square]));
        let square = reference_input(0, &[3, 3]);
        assert_eq!(program.interpret(vec![square.clone()]), Array::einsum("ii->i", [&square]));

        // The inferred type of a plan validates every operation of the sum, like its execution does. An input that is
        // unreduced over a mesh axis has no index arrays, so both reject it.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let unreduced_type =
            ArrayType::new(DataType::F64, Shape::new(vec![dynamic_extent.clone(), dynamic_extent.clone()]))
                .with_sharding(Sharding::replicated(mesh, 2).with_unreduced_axes(["x"]).unwrap())
                .unwrap();
        let plan = "ii->i"
            .parse::<EinsumSpecification>()
            .unwrap()
            .plan(std::slice::from_ref(&unreduced_type), &EinsumOptions::new())
            .unwrap();
        let staged = ArrayContext::trace(
            |inputs: Vec<DomainTracer<ArrayContext>>| plan.execute(&inputs),
            vec![unreduced_type.clone()],
        );
        assert_eq!(
            plan.output_type(),
            Err(ProgramError::Type(TypeError::invalid(format!(
                "`iota_like` cannot produce coordinates of type `{unreduced_type}` because it is unreduced over mesh \
                 axes",
            )))),
        );
        assert_eq!(plan.output_type().err(), staged.err());

        // The axes of a repeated label may have distinct dimensions whose extents are provably equal.
        let proven_extent = Dimension::Dynamic(DimensionVariable::new("p", DimensionBounds::new(2, Some(3)).unwrap()));
        let (_, program) =
            trace("ii->i", vec![ArrayType::new(DataType::F64, Shape::new(vec![proven_extent.clone(), 2.into()]))]);
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[p, 2] .
                let %1:i64[p, 2] = iota_like [dimension=1, data_type=i64] %0
                    %2:i64[p, 2] = iota_like [dimension=0, data_type=i64] %0
                    %3:bool[p, 2] = compare [direction=Equal] %1 %2
                    %4:f64[p, 2] = zero_like %0
                    %5:f64[p, 2] = select %3 %0 %4
                    %6:f64[2] = reduce [kind=sum, axes=[0]] %5
                in (%6)
            "}
            .trim_end(),
        );
        let square = reference_input(0, &[2, 2]);
        assert_eq!(program.interpret(vec![square.clone()]), Array::einsum("ii->i", [&square]));

        // A label that two inputs share may likewise have distinct dimensions whose extents are provably equal, as
        // a contracted label and as a label that the output keeps, which keeps the static dimension.
        let proven_type = ArrayType::new(DataType::F64, Shape::new(vec![proven_extent]));
        let static_type = ArrayType::new_static(DataType::F64, [2]);
        let vectors = [reference_input(0, &[2]), reference_input(1, &[2])];
        let (_, program) = trace("i,i->", vec![proven_type.clone(), static_type.clone()]);
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[p], %1:f64[2] .
                let %2:f64[] = dot [
                    dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                ] %0 %1
                in (%2)
            "}
            .trim_end(),
        );
        assert_eq!(program.interpret(vectors.to_vec()), Array::einsum("i,i->", vectors.iter()));
        let (_, program) = trace("i,i->i", vec![proven_type.clone(), static_type.clone()]);
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[p], %1:f64[2] .
                let %2:f64[2] = dot [
                    dimensions=(lhs_contracting=[], rhs_contracting=[], lhs_batching=[0], rhs_batching=[0]),
                ] %0 %1
                in (%2)
            "}
            .trim_end(),
        );
        assert_eq!(program.interpret(vectors.to_vec()), Array::einsum("i,i->i", vectors.iter()));
        let (_, program) = trace("i,i,i->i", vec![proven_type.clone(), static_type.clone(), static_type.clone()]);
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[p], %1:f64[2], %2:f64[2] .
                let %3:f64[2] = dot [
                    dimensions=(lhs_contracting=[], rhs_contracting=[], lhs_batching=[0], rhs_batching=[0]),
                ] %0 %1
                    %4:f64[2] = dot [
                        dimensions=(lhs_contracting=[], rhs_contracting=[], lhs_batching=[0], rhs_batching=[0]),
                    ] %2 %3
                in (%4)
            "}
            .trim_end(),
        );
        let three_vectors = [&vectors[0], &vectors[1], &vectors[0]];
        assert_eq!(
            program.interpret(three_vectors.iter().map(|vector| (*vector).clone()).collect()),
            Array::einsum("i,i,i->i", three_vectors),
        );
        let plan = "i,i->i"
            .parse::<EinsumSpecification>()
            .unwrap()
            .plan(&[proven_type, static_type.clone()], &EinsumOptions::new());
        assert_eq!(plan.unwrap().output_type(), Ok(static_type));

        // A dynamic extent whose bounds admit only one is broadcast like a static extent of one. Its axis is summed
        // away, because a reshape cannot remove a dynamic axis.
        let singleton_extent =
            Dimension::Dynamic(DimensionVariable::new("s", DimensionBounds::new(1, Some(2)).unwrap()));
        let singleton_type = ArrayType::new(DataType::F64, Shape::new(vec![singleton_extent.clone(), 3.into()]));
        let (_, program) = trace("ij,ij->i", vec![singleton_type, ArrayType::new_static(DataType::F64, [2, 3])]);
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[s, 3], %1:f64[2, 3] .
                let %2:f64[3] = reduce [kind=sum, axes=[0]] %0
                    %3:f64[2] = dot [
                        dimensions=(lhs_contracting=[0], rhs_contracting=[1], lhs_batching=[], rhs_batching=[]),
                    ] %2 %1
                in (%3)
            "}
            .trim_end(),
        );
        let singleton = reference_input(0, &[1, 3]);
        let matrix = reference_input(1, &[2, 3]);
        assert_eq!(
            program.interpret(vec![singleton.clone(), matrix.clone()]),
            Array::einsum("ij,ij->i", [&singleton, &matrix]),
        );

        // The sums that take a diagonal and that remove an axis of extent one for inputs with dynamic extents need a
        // zero, which `f8e8m0fnu` does not have. Its values are therefore summed at `f32` and converted back, so that
        // such inputs give the results of their static counterparts, with and without an accumulation type. Without
        // an accumulation type, the contraction of the second einsum below cannot sum at `f8e8m0fnu`.
        let ones = |shape: &[usize]| {
            let count = shape.iter().product::<usize>();
            let ones = Array::from_elements(ArrayType::new_static(DataType::F32, shape.to_vec()), &vec![1.0f32; count]);
            ones.unwrap().convert_element_type(DataType::F8E8M0FNU).unwrap()
        };
        let narrow = |dimensions: Vec<Dimension>| ArrayType::new(DataType::F8E8M0FNU, Shape::new(dimensions));
        let stage = |subscripts: &str, input_types: Vec<ArrayType>, accumulation_type: Option<DataType>| {
            let options = EinsumOptions::new().with_accumulation_type(accumulation_type);
            let plan = subscripts.parse::<EinsumSpecification>().unwrap().plan(&input_types, &options).unwrap();
            let (output_type, program) =
                ArrayContext::trace(|inputs: Vec<DomainTracer<ArrayContext>>| plan.execute(&inputs), input_types)
                    .unwrap();
            assert_eq!(plan.output_type(), Ok(output_type));
            program
        };
        let diagonal_type = narrow(vec![dynamic_extent.clone(), dynamic_extent.clone()]);
        let program = stage("ii->i", vec![diagonal_type.clone()], Some(DataType::F32));
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f8e8m0fnu[n, n] .
                let %1:f32[n, n] = convert_element_type [data_type=f32] %0
                    %2:i64[n, n] = iota_like [dimension=1, data_type=i64] %1
                    %3:i64[n, n] = iota_like [dimension=0, data_type=i64] %1
                    %4:bool[n, n] = compare [direction=Equal] %2 %3
                    %5:f32[n, n] = zero_like %1
                    %6:f32[n, n] = select %4 %1 %5
                    %7:f32[n] = reduce [kind=sum, axes=[0]] %6
                    %8:f8e8m0fnu[n] = convert_element_type [data_type=f8e8m0fnu] %7
                    %9:f32[n] = convert_element_type [data_type=f32] %8
                in (%9)
            "}
            .trim_end(),
        );
        assert_eq!(program.interpret(vec![ones(&[2, 2])]), Ok(Array::vector(vec![1.0f32, 1.0]).unwrap()));
        let program = stage("ii->i", vec![diagonal_type], None);
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f8e8m0fnu[n, n] .
                let %1:f32[n, n] = convert_element_type [data_type=f32] %0
                    %2:i64[n, n] = iota_like [dimension=1, data_type=i64] %1
                    %3:i64[n, n] = iota_like [dimension=0, data_type=i64] %1
                    %4:bool[n, n] = compare [direction=Equal] %2 %3
                    %5:f32[n, n] = zero_like %1
                    %6:f32[n, n] = select %4 %1 %5
                    %7:f32[n] = reduce [kind=sum, axes=[0]] %6
                    %8:f8e8m0fnu[n] = convert_element_type [data_type=f8e8m0fnu] %7
                in (%8)
            "}
            .trim_end(),
        );
        assert_eq!(program.interpret(vec![ones(&[2, 2])]), Ok(ones(&[2])));
        let program = stage(
            "ij,ij->j",
            vec![narrow(vec![singleton_extent, 2.into()]), narrow(vec![3.into(), 2.into()])],
            Some(DataType::F32),
        );
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f8e8m0fnu[s, 2], %1:f8e8m0fnu[3, 2] .
                let %2:f32[s, 2] = convert_element_type [data_type=f32] %0
                    %3:f32[2] = reduce [kind=sum, axes=[0]] %2
                    %4:f8e8m0fnu[2] = convert_element_type [data_type=f8e8m0fnu] %3
                    %5:f32[3, 2] = convert_element_type [data_type=f32] %1
                    %6:f32[2] = reduce [kind=sum, axes=[0]] %5
                    %7:f32[2] = convert_element_type [data_type=f32] %4
                    %8:f32[2] = dot [
                        dimensions=(lhs_contracting=[], rhs_contracting=[], lhs_batching=[0], rhs_batching=[0]),
                        accumulation_type=f32,
                    ] %7 %6
                in (%8)
            "}
            .trim_end(),
        );
        assert_eq!(
            program.interpret(vec![ones(&[1, 2]), ones(&[3, 2])]),
            Ok(Array::vector(vec![3.0f32, 3.0]).unwrap()),
        );
        let options = EinsumOptions::new().with_accumulation_type(DataType::F32);
        assert_eq!(
            Array::einsum_with_options(&"ij,ij->j".parse().unwrap(), [&ones(&[1, 2]), &ones(&[3, 2])], &options),
            Ok(Array::vector(vec![3.0f32, 3.0]).unwrap()),
        );
    }

    #[test]
    fn test_einsum_provenance() {
        // The instructions of an inline einsum are attributed to a scope named after its specification, and so are
        // the ones of a composite call that contracts inline.
        let scope = |subscripts: &str| Provenance::scope(ProvenanceScope::new(subscripts), Provenance::unknown());
        let function = einsum::<ArrayContext>("ij , jk -> ik").unwrap();
        let (_, program) = ArrayContext::trace(
            |inputs: Vec<DomainTracer<ArrayContext>>| {
                let chain = DomainTracer::<ArrayContext>::einsum("ij,jk,kl->il", inputs.iter())?;
                function.call(vec![chain, inputs[1].clone()])
            },
            vec![ArrayType::new_static(DataType::F64, [2, 2]); 3],
        )
        .unwrap();
        let provenances = program
            .instructions()
            .iter()
            .map(|instruction| instruction.provenance().clone())
            .collect::<Vec<_>>();
        assert_eq!(provenances, vec![scope("ij,jk,kl->il"), scope("ij,jk,kl->il"), scope("ij,jk->ik")]);
    }

    #[test]
    fn test_einsum_manual_variation() {
        // The pairwise contraction aligns the manual variation of its inputs, and the inferred output type of the
        // plan models that alignment.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let varying = Sharding::replicated(mesh.clone(), 2).with_varying_manual_axes(["x"]).unwrap();
        let lhs_type = ArrayType::new_static(DataType::F64, [2, 3]).with_sharding(varying.clone()).unwrap();
        let rhs_type = ArrayType::new_static(DataType::F64, [3, 4]);
        let placed_type = rhs_type.clone().with_sharding(Sharding::replicated(mesh.clone(), 2)).unwrap();
        let varying_type = rhs_type.clone().with_sharding(varying.clone()).unwrap();
        let output_type = ArrayType::new_static(DataType::F64, [2, 4]).with_sharding(varying).unwrap();
        let (outputs, program) = DomainTracingContext::<ArrayContext>::trace_with_named_axes(
            |inputs| Ok(vec![Einsum::einsum("ij,jk->ik", inputs.iter())?]),
            vec![lhs_type.clone(), rhs_type.clone()],
            vec![("x".to_string(), NamedAxis::Mesh { mesh, axis: 0, size: 2, checks_manual_variation: true })],
        )
        .unwrap();
        assert_eq!(outputs, vec![output_type.clone()]);
        assert_eq!(
            program.to_string(),
            formatdoc! {"
                lambda %0:{lhs_type}, %1:{rhs_type} .
                let %2:{placed_type} = broadcast [
                    output_type={placed_type},
                    output_axes=[0, 1],
                ] %1
                    %3:{varying_type} = parallel_vary [axis_name=\"x\"] %2
                    %4:{output_type} = dot [
                        dimensions=(lhs_contracting=[1], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                    ] %0 %3
                in (%4)
            "}
            .trim_end(),
        );
        let plan = "ij,jk->ik"
            .parse::<EinsumSpecification>()
            .unwrap()
            .plan(&[lhs_type, rhs_type], &EinsumOptions::new())
            .unwrap();
        assert_eq!(plan.output_type(), Ok(output_type));
        assert_eq!(plan.infer().unwrap().1, program.instructions().len());
    }

    #[test]
    fn test_einsum_array_ir() {
        // Array IR values contract through their array views, so dynamic extents that inputs share are supported.
        let extent = Dimension::Dynamic(DimensionVariable::new("n", DimensionBounds::new(1, Some(8)).unwrap()));
        let lhs_type = ArrayType::new(DataType::F64, Shape::new(vec![extent.clone(), 3.into()]));
        let rhs_type = ArrayType::new(DataType::F64, Shape::new(vec![3.into(), extent.clone()]));
        let (_, program) = DomainTracingContext::<EagerContext<ArrayIrValue<Array>, ArrayIrOperation<Array>>>::trace(
            |inputs: Vec<_>| Einsum::einsum("ij,jk,kj->i", inputs.iter()),
            vec![ArrayIrType::from(lhs_type.clone()), ArrayIrType::from(rhs_type.clone()), ArrayIrType::from(lhs_type)],
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[n, 3], %1:f64[3, n], %2:f64[n, 3] .
                let %3:f64[3] = dot [
                    dimensions=(lhs_contracting=[1], rhs_contracting=[0], lhs_batching=[0], rhs_batching=[1]),
                ] %1 %2
                    %4:f64[n] = dot [
                        dimensions=(lhs_contracting=[1], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                    ] %0 %3
                in (%4)
            "}
            .trim_end(),
        );
        let inputs = [reference_input(0, &[2, 3]), reference_input(1, &[3, 2]), reference_input(2, &[2, 3])];
        assert_eq!(
            program.interpret(inputs.iter().cloned().map(ArrayIrValue::Array).collect::<Vec<_>>()),
            Ok(ArrayIrValue::Array(Array::einsum("ij,jk,kj->i", inputs.iter()).unwrap())),
        );

        // An extent of one broadcasts against a dynamic extent of the same label.
        let (_, program) = DomainTracingContext::<EagerContext<ArrayIrValue<Array>, ArrayIrOperation<Array>>>::trace(
            |inputs: Vec<_>| Einsum::einsum("ij,j->ij", inputs.iter()),
            vec![
                ArrayIrType::from(ArrayType::new_static(DataType::F64, [2, 1])),
                ArrayIrType::from(ArrayType::new(DataType::F64, Shape::new(vec![extent]))),
            ],
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[2, 1], %1:f64[n] .
                let %2:f64[2] = reshape [shape=[2]] %0
                    %3:f64[2, n] = dot [
                        dimensions=(lhs_contracting=[], rhs_contracting=[], lhs_batching=[], rhs_batching=[]),
                    ] %2 %1
                in (%3)
            "}
            .trim_end(),
        );
        let broadcast = [reference_input(0, &[2, 1]), reference_input(1, &[3])];
        assert_eq!(
            program.interpret(broadcast.iter().cloned().map(ArrayIrValue::Array).collect::<Vec<_>>()),
            Ok(ArrayIrValue::Array(Array::einsum("i,j->ij", [&reference_input(0, &[2]), &broadcast[1]]).unwrap())),
        );

        // Concrete array IR values contract their array members, while first-class dimension members are rejected.
        let values = inputs.iter().cloned().map(ArrayIrValue::Array).collect::<Vec<_>>();
        assert_eq!(
            ArrayIrValue::einsum("ij,jk->ik", [&values[0], &values[1]]),
            Ok(ArrayIrValue::Array(Array::einsum("ij,jk->ik", [&inputs[0], &inputs[1]]).unwrap())),
        );
        let dimension = ArrayIrValue::<Array>::Dimension(DimensionValue::constant(2).unwrap());
        assert_eq!(
            ArrayIrValue::einsum("ij,jk->ik", [&values[0], &dimension]),
            Err(ProgramError::Type(TypeError::invalid("expected array type but got dimension type"))),
        );
    }

    #[test]
    fn test_einsum_batching() {
        // Each batch item is contracted independently, with a mapped input next to a replicated one, including for
        // Boolean inputs.
        let matrices = reference_input(0, &[2, 2, 3]);
        let vector = reference_input(1, &[3]);
        let batched = batch(
            |(matrix, vector)| Einsum::einsum("ij,j->i", [&matrix, &vector]),
            (matrices.clone(), vector.clone()),
            (BatchAxis::new(0), BatchAxis::replicated()),
            BatchAxis::new(0),
            None,
        )
        .unwrap();
        assert_eq!(batched, Array::einsum("bij,j->bi", [&matrices, &vector]).unwrap());
        let rhs = Array::matrix(2, 2, vec![false, true, true, true]).unwrap();
        let batched = batch(
            |(lhs, rhs)| Einsum::einsum("ij,jk->ik", [&lhs, &rhs]),
            (
                Array::from_elements(
                    ArrayType::new_static(DataType::Boolean, [2, 2, 2]),
                    &[true, false, false, false, false, true, true, true],
                )
                .unwrap(),
                rhs,
            ),
            (BatchAxis::new(0), BatchAxis::replicated()),
            BatchAxis::new(0),
            None,
        )
        .unwrap();
        assert_eq!(
            batched,
            Array::from_elements(
                ArrayType::new_static(DataType::Boolean, [2, 2, 2]),
                &[false, true, false, false, true, true, true, true],
            )
            .unwrap(),
        );
    }

    #[test]
    fn test_einsum_differentiation() {
        // An einsum is linear in each input, so its tangent with respect to one input is the einsum of that tangent.
        let matrix = reference_input(0, &[2, 3]);
        let vector = reference_input(1, &[3]);
        let tangent = reference_input(2, &[2, 3]);
        assert_eq!(
            differentiate_at(matrix.clone())
                .with_captures(vector.clone())
                .jvp(tangent.clone(), |matrix, vector| Einsum::einsum("ij,j->i", [&matrix, &vector])),
            Ok((
                Array::einsum("ij,j->i", [&matrix, &vector]).unwrap(),
                Array::einsum("ij,j->i", [&tangent, &vector]).unwrap(),
            )),
        );

        // A contraction under an algorithm stays differentiable when its accumulation type is of another kind,
        // because that type is converted from the floating-point result of the algorithm.
        let specification = "i,i->".parse::<EinsumSpecification>().unwrap();
        let options = EinsumOptions::new()
            .with_precision(DotAlgorithmPreset::F32_F32_F32)
            .with_accumulation_type(DataType::C64);
        let lhs = Array::vector(vec![1.5f32, 2.0]).unwrap();
        let rhs = Array::vector(vec![4.0f32, 0.5]).unwrap();
        let tangent = Array::vector(vec![1.0f32, 2.0]).unwrap();
        assert_eq!(
            differentiate_at(lhs).with_captures(rhs).jvp(tangent, |lhs, rhs| Einsum::einsum_with_options(
                &specification,
                [&lhs, &rhs],
                &options,
            )),
            Ok((Array::scalar(Complex::new(7.0f32, 0.0)).unwrap(), Array::scalar(Complex::new(5.0f32, 0.0)).unwrap())),
        );

        // Reverse mode transposes every step, including the diagonal of a repeated label and a multiple step path.
        check_gradient!(
            |input| Einsum::einsum(
                "iij,jk,k->",
                [&input, &input.einsum_with("iij->ij", [])?, &input.einsum_with("iij->j", [])?],
            ),
            at = reference_input(0, &[3, 3, 3]),
            step = 1e-4,
            tolerance = 1e-5,
        );

        // Reverse mode also transposes a contraction whose shared label has distinct dimensions with provably equal
        // extents, with respect to either input.
        let proven_extent = Dimension::Dynamic(DimensionVariable::new("p", DimensionBounds::new(2, Some(3)).unwrap()));
        let input_types = vec![
            ArrayType::new(DataType::F64, Shape::new(vec![proven_extent])),
            ArrayType::new_static(DataType::F64, [2]),
        ];
        let gradient = |linear: usize, known: usize| {
            let (_, program) = ArrayContext::trace(
                |inputs: Vec<DomainTracer<ArrayContext>>| {
                    differentiate_at(inputs[linear].clone())
                        .with_captures(inputs[known].clone())
                        .gradient(|linear, known| Einsum::einsum("i,i->", [&linear, &known]))
                        .map_err(ProgramError::from)
                },
                input_types.clone(),
            )
            .unwrap();
            program
        };
        let vectors = vec![reference_input(0, &[2]), reference_input(1, &[2])];
        let program = gradient(0, 1);
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[p], %1:f64[2] .
                let %2:f64[] = dot [
                    dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                ] %0 %1
                    %3:f64[] = one [type=f64[]]
                    %4:f64[2] = dot [
                        dimensions=(lhs_contracting=[], rhs_contracting=[], lhs_batching=[], rhs_batching=[]),
                    ] %3 %1
                in (%4)
            "}
            .trim_end(),
        );
        assert_eq!(program.interpret(vectors.clone()), Ok(vectors[1].clone()));
        let program = gradient(1, 0);
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[p], %1:f64[2] .
                let %2:f64[] = dot [
                    dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                ] %1 %0
                    %3:f64[] = one [type=f64[]]
                    %4:f64[p] = dot [
                        dimensions=(lhs_contracting=[], rhs_contracting=[], lhs_batching=[], rhs_batching=[]),
                    ] %3 %0
                in (%4)
            "}
            .trim_end(),
        );
        assert_eq!(program.interpret(vectors.clone()), Ok(vectors[0].clone()));
    }

    #[test]
    fn test_einsum_with() {
        let matrix = Array::matrix(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let vector = Array::vector(vec![10.0, 100.0]).unwrap();
        assert_eq!(matrix.einsum_with("ij,j->i", [&vector]), Ok(Array::vector(vec![210.0, 430.0]).unwrap()));
        assert_eq!(matrix.einsum_with("ii", []), Ok(Array::scalar(5.0).unwrap()));
    }

    #[test]
    fn test_einsum_with_options() {
        // Each of these path strategies computes the same result.
        let specification = "ij,jk,kl->il".parse::<EinsumSpecification>().unwrap();
        let inputs = [reference_input(0, &[2, 3]), reference_input(1, &[3, 4]), reference_input(2, &[4, 2])];
        let expected = Array::einsum("ij,jk,kl->il", inputs.iter()).unwrap();
        for path in [
            EinsumPathStrategy::Auto,
            EinsumPathStrategy::Optimal,
            EinsumPathStrategy::Greedy,
            EinsumPathStrategy::Unoptimized,
            EinsumPathStrategy::explicit([(0, 2), (0, 1)]),
        ] {
            let options = EinsumOptions::new().with_path_strategy(path.clone());
            assert_eq!(
                Array::einsum_with_options(&specification, inputs.iter(), &options),
                Ok(expected.clone()),
                "{path:?}",
            );
        }

        // The path strategy decides the contractions that are computed, so an explicit path that starts with an
        // outer product of the first and the last input stages it.
        let options = EinsumOptions::new().with_path_strategy(EinsumPathStrategy::explicit([(0, 2), (0, 1)]));
        let (_, program) = ArrayContext::trace(
            |inputs: Vec<DomainTracer<ArrayContext>>| {
                DomainTracer::<ArrayContext>::einsum_with_options(&specification, inputs.iter(), &options)
            },
            static_types(DataType::F64, &[&[2, 3], &[3, 4], &[4, 2]]),
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[2, 3], %1:f64[3, 4], %2:f64[4, 2] .
                let %3:f64[4, 2, 2, 3] = dot [
                    dimensions=(lhs_contracting=[], rhs_contracting=[], lhs_batching=[], rhs_batching=[]),
                ] %2 %0
                    %4:f64[2, 2] = dot [
                        dimensions=(lhs_contracting=[3, 0], rhs_contracting=[0, 1], lhs_batching=[], rhs_batching=[]),
                    ] %3 %1
                    %5:f64[2, 2] = transpose [permutation=[1, 0]] %4
                in (%5)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_einsum_with_options_accumulation_type() {
        // An accumulation type is the element type of the output, and contractions and sums accumulate at it. The
        // `bf16` inputs below are exact, and the results `255² + 0.5² = 65025.25` and `255 + 0.5 = 255.5` are exact at
        // `f32` but round to `65024` and `256` at `bf16`.
        let narrow = Array::matrix(1, 2, vec![bf16::from_f32(255.0), bf16::from_f32(0.5)]).unwrap();
        let single = EinsumOptions::new().with_accumulation_type(DataType::F32);
        assert_eq!(
            Array::einsum_with_options(&"ij,kj->ik".parse().unwrap(), [&narrow, &narrow], &single),
            Ok(Array::matrix(1, 1, vec![65025.25f32]).unwrap()),
        );
        assert_eq!(
            Array::einsum("ij,kj->ik", [&narrow, &narrow]),
            Ok(Array::matrix(1, 1, vec![bf16::from_f32(65024.0)]).unwrap()),
        );
        assert_eq!(
            Array::einsum_with_options(&"ij->i".parse().unwrap(), [&narrow], &single),
            Ok(Array::vector(vec![255.5f32]).unwrap()),
        );
        assert_eq!(Array::einsum("ij->i", [&narrow]), Ok(Array::vector(vec![bf16::from_f32(256.0)]).unwrap()));

        // Integer inputs accumulate at a floating-point type in every form of an einsum. A contraction converts its
        // inputs first, because a `dot` accumulates integers only at integer types, and a sum converts its input.
        let integers = Array::matrix(2, 2, vec![1i32, 2, 3, 4]).unwrap();
        assert_eq!(
            Array::einsum_with_options(&"ij,jk->ik".parse().unwrap(), [&integers, &integers], &single),
            Ok(Array::matrix(2, 2, vec![7.0f32, 10.0, 15.0, 22.0]).unwrap()),
        );
        assert_eq!(
            Array::einsum_with_options(&"ij,jk->i".parse().unwrap(), [&integers, &integers], &single),
            Ok(Array::vector(vec![17.0f32, 37.0]).unwrap()),
        );
        assert_eq!(
            Array::einsum_with_options(&"ij->i".parse().unwrap(), [&integers], &single),
            Ok(Array::vector(vec![3.0f32, 7.0]).unwrap()),
        );
        let long = EinsumOptions::new().with_accumulation_type(DataType::I64);
        assert_eq!(
            Array::einsum_with_options(&"ij,jk->ik".parse().unwrap(), [&integers, &integers], &long),
            Ok(Array::matrix(2, 2, vec![7i64, 10, 15, 22]).unwrap()),
        );

        // The 8-bit floating-point types promote to no other type, and their sums still accumulate at a wider
        // accumulation type. The sum `7 + 7 + 7 = 21` below is exact at `f32` and is not representable at
        // `f8e4m3fn`, which holds four significant bits.
        let sevens = Array::matrix(1, 3, vec![7.0f32; 3]).unwrap().convert_element_type(DataType::F8E4M3FN).unwrap();
        let ones = Array::vector(vec![1.0f32; 2]).unwrap().convert_element_type(DataType::F8E4M3FN).unwrap();
        assert_eq!(
            Array::einsum_with_options(&"ij,k->i".parse().unwrap(), [&sevens, &ones], &single),
            Ok(Array::vector(vec![42.0f32]).unwrap()),
        );

        // A sum converts its input unless the input already has the type that the two promote to, like in JAX. The
        // types `bf16` and `f16` promote to `f32`, so the sum below runs at `f16`, where `256 + 1` is exact, while
        // `bf16` rounds it to `256`. An `i8` and a `u16` promote to `i32`, so the sum of two `100`s runs at `u16` and
        // does not wrap around.
        let brain_floats = Array::vector(vec![bf16::from_f32(256.0), bf16::from_f32(1.0)]).unwrap();
        let half = EinsumOptions::new().with_accumulation_type(DataType::F16);
        assert_eq!(
            Array::einsum_with_options(&"i->".parse().unwrap(), [&brain_floats], &half),
            Ok(Array::scalar(f16::from_f32(257.0)).unwrap()),
        );
        let bytes = Array::vector(vec![100i8, 100]).unwrap();
        let unsigned = EinsumOptions::new().with_accumulation_type(DataType::U16);
        assert_eq!(
            Array::einsum_with_options(&"i->".parse().unwrap(), [&bytes], &unsigned),
            Ok(Array::scalar(200u16).unwrap()),
        );

        // A contraction converts integers to a type of the other signedness that is at least as wide, which a `dot`
        // does not accumulate at itself, and a narrower type is rejected.
        let unsigned_bytes = Array::vector(vec![1u8, 2]).unwrap();
        let integer = EinsumOptions::new().with_accumulation_type(DataType::I32);
        assert_eq!(
            Array::einsum_with_options(&"i,i->".parse().unwrap(), [&unsigned_bytes, &unsigned_bytes], &integer),
            Ok(Array::scalar(5i32).unwrap()),
        );
        let integer_vector = Array::vector(vec![1i32, 2]).unwrap();
        let byte = EinsumOptions::new().with_accumulation_type(DataType::I8);
        assert_eq!(
            Array::einsum_with_options(&"i,i->".parse().unwrap(), [&integer_vector, &integer_vector], &byte),
            Err(ProgramError::Type(TypeError::invalid(
                "`dot` input data type `i32` cannot accumulate at data type `i8`",
            ))),
        );

        // Floating-point inputs are contracted at their own type and the result is converted to an accumulation type
        // of another kind, so `1.5² + 2.5² = 8.5` is truncated once. The results of a chain are converted after each
        // contraction, and the inputs that they meet are converted before the next one, like in JAX.
        let fractions = Array::vector(vec![1.5f32, 2.5]).unwrap();
        let fraction_matrix = Array::matrix(2, 2, vec![1.5f32, 2.5, 0.5, 0.5]).unwrap();
        assert_eq!(
            Array::einsum_with_options(&"i,i->".parse().unwrap(), [&fractions, &fractions], &integer),
            Ok(Array::scalar(8i32).unwrap()),
        );
        assert_eq!(
            Array::einsum_with_options(&"i->".parse().unwrap(), [&fractions], &integer),
            Ok(Array::scalar(4i32).unwrap()),
        );
        assert_eq!(
            Array::einsum_with_options(&"ij,j->i".parse().unwrap(), [&fraction_matrix, &fractions], &integer),
            Ok(Array::vector(vec![8i32, 2]).unwrap()),
        );
        assert_eq!(
            Array::einsum_with_options(
                &"ij,jk,kl->il".parse().unwrap(),
                [&fraction_matrix, &fraction_matrix, &fraction_matrix],
                &integer,
            ),
            Ok(Array::matrix(2, 2, vec![3i32, 6, 1, 2]).unwrap()),
        );
        let small = Array::matrix(2, 2, vec![1u8, 2, 3, 4]).unwrap();
        assert_eq!(
            Array::einsum_with_options(&"ij,jk,kl->il".parse().unwrap(), [&small, &small, &small], &integer),
            Ok(Array::matrix(2, 2, vec![37i32, 54, 81, 118]).unwrap()),
        );

        // Distinct 8-bit floating-point types are contracted natively when an accumulation type is requested.
        let matrix = Array::matrix(2, 2, vec![1.0f32, 2.0, 3.0, 4.0]).unwrap();
        let lhs = matrix.convert_element_type(DataType::F8E4M3FN).unwrap();
        let rhs = matrix.convert_element_type(DataType::F8E5M2).unwrap();
        assert_eq!(
            Array::einsum_with_options(&"ij,jk->ik".parse().unwrap(), [&lhs, &rhs], &single),
            Ok(Array::matrix(2, 2, vec![7.0f32, 10.0, 15.0, 22.0]).unwrap()),
        );
        let vector = Array::vector(vec![1.0f32, 2.0]).unwrap();
        let narrow_vector = vector.convert_element_type(DataType::F8E4M3FN).unwrap();
        assert_eq!(
            Array::einsum_with_options(&"ij,jk,k->i".parse().unwrap(), [&lhs, &rhs, &narrow_vector], &single),
            Array::einsum("ij,jk,k->i", [&matrix, &matrix, &vector]),
        );
        assert_eq!(
            Array::einsum("ij,jk->ik", [&lhs, &rhs]),
            Err(ProgramError::Type(TypeError::invalid(
                "`einsum` inputs have the element types `f8e4m3fn`, `f8e5m2`, which promote to no common type, so \
                 they require an accumulation type",
            ))),
        );

        // An accumulation type of another kind does not round a floating-point product twice. Inputs are converted
        // first for a complex accumulation type, so `1.0078125²` keeps the `2⁻¹⁴` that `bf16` drops. For an integer
        // accumulation type the contraction computes at the type of its precision, so `1.4140625² ≈ 1.9996` is
        // rounded to `2` at `bf16` without an algorithm and is truncated to `1` with one that computes at `f32`.
        let close_to_one = Array::vector(vec![bf16::from_f32(1.0078125)]).unwrap();
        let complex_single = EinsumOptions::new().with_accumulation_type(DataType::C64);
        assert_eq!(
            Array::einsum_with_options(&"i,i->".parse().unwrap(), [&close_to_one, &close_to_one], &complex_single),
            Ok(Array::scalar(Complex::new(1.0078125f32.powi(2), 0.0)).unwrap()),
        );
        let close_to_root = Array::vector(vec![bf16::from_f32(1.4140625)]).unwrap();
        assert_eq!(
            Array::einsum_with_options(&"i,i->".parse().unwrap(), [&close_to_root, &close_to_root], &integer),
            Ok(Array::scalar(2i32).unwrap()),
        );
        let integer_algorithm = integer.clone().with_precision(DotAlgorithmPreset::F32_F32_F32);
        assert_eq!(
            Array::einsum_with_options(&"i,i->".parse().unwrap(), [&close_to_root, &close_to_root], &integer_algorithm),
            Ok(Array::scalar(1i32).unwrap()),
        );
        let close_to_one = Array::vector(vec![1.0000001f32]).unwrap();
        let complex_double = EinsumOptions::new().with_accumulation_type(DataType::C128);
        assert_eq!(
            Array::einsum_with_options(&"i,i->".parse().unwrap(), [&close_to_one, &close_to_one], &complex_double),
            Ok(Array::scalar(Complex::new(1.0000002384185933f64, 0.0)).unwrap()),
        );

        // Complex inputs are contracted at their own type for a real or integer accumulation type that is at least
        // as wide as their components, and the result keeps its real component. A wider complex type converts the
        // inputs first, and a narrower type is rejected.
        let complex = Array::vector(vec![Complex::new(1.5f32, 0.5), Complex::new(2.5f32, 0.25)]).unwrap();
        let contract = |accumulation_type: DataType| {
            let options = EinsumOptions::new().with_accumulation_type(accumulation_type);
            Array::einsum_with_options(&"i,i->".parse().unwrap(), [&complex, &complex], &options)
        };
        assert_eq!(contract(DataType::F32), Ok(Array::scalar(8.1875f32).unwrap()));
        assert_eq!(contract(DataType::F64), Ok(Array::scalar(8.1875f64).unwrap()));
        assert_eq!(contract(DataType::I32), Ok(Array::scalar(8i32).unwrap()));
        assert_eq!(contract(DataType::C128), Ok(Array::scalar(Complex::new(8.1875f64, 2.75)).unwrap()));
        assert_eq!(
            contract(DataType::F16),
            Err(ProgramError::Type(TypeError::invalid(
                "`dot` input data type `c64` cannot accumulate at data type `f16`",
            ))),
        );
        assert_eq!(
            Array::einsum_with_options(&"i->".parse().unwrap(), [&complex], &single),
            Ok(Array::scalar(4.0f32).unwrap()),
        );
        assert_eq!(
            Array::einsum_with_options(&"i,i,i->".parse().unwrap(), [&complex, &complex, &complex], &single),
            Ok(Array::scalar(18.46875f32).unwrap()),
        );

        // A diagonal that is kept is converted like the input of a sum, because JAX takes it with a sum. The complex
        // diagonal below therefore loses its imaginary components before it is contracted, also when it is a masked
        // sum for inputs with dynamic extents.
        let diagonal =
            [Complex::new(1.0f32, 1.0), Complex::new(0.0, 0.0), Complex::new(0.0, 0.0), Complex::new(2.0, 1.0)];
        let complex_matrix = Array::matrix(2, 2, diagonal.to_vec()).unwrap();
        let complex_vector = Array::vector(vec![Complex::new(1.0f32, 1.0), Complex::new(2.0, 1.0)]).unwrap();
        let double = EinsumOptions::new().with_accumulation_type(DataType::F64);
        let kept_diagonal = "ii,i->".parse::<EinsumSpecification>().unwrap();
        assert_eq!(
            Array::einsum_with_options(&kept_diagonal, [&complex_matrix, &complex_vector], &double),
            Ok(Array::scalar(5.0f64).unwrap()),
        );
        let dynamic_extent = Dimension::Dynamic(DimensionVariable::new("n", DimensionBounds::new(1, Some(8)).unwrap()));
        let (_, program) = ArrayContext::trace(
            |inputs: Vec<DomainTracer<ArrayContext>>| {
                DomainTracer::<ArrayContext>::einsum_with_options(&kept_diagonal, inputs.iter(), &double)
            },
            vec![
                ArrayType::new(DataType::C64, Shape::new(vec![dynamic_extent.clone(), dynamic_extent.clone()])),
                ArrayType::new(DataType::C64, Shape::new(vec![dynamic_extent])),
            ],
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:c64[n, n], %1:c64[n] .
                let %2:i64[n, n] = iota_like [dimension=1, data_type=i64] %0
                    %3:i64[n, n] = iota_like [dimension=0, data_type=i64] %0
                    %4:bool[n, n] = compare [direction=Equal] %2 %3
                    %5:c64[n, n] = zero_like %0
                    %6:c64[n, n] = select %4 %0 %5
                    %7:c64[n] = reduce [kind=sum, axes=[0]] %6
                    %8:f64[n] = convert_element_type [data_type=f64] %7
                    %9:f64[n] = convert_element_type [data_type=f64] %1
                    %10:f64[] = dot [
                        dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                        accumulation_type=f64,
                    ] %8 %9
                in (%10)
            "}
            .trim_end(),
        );
        assert_eq!(program.interpret(vec![complex_matrix, complex_vector]), Ok(Array::scalar(5.0f64).unwrap()));

        // The path decides which partial results an accumulation type converts. The first product below is
        // truncated to `3` or to `2`, and the remaining input is truncated to `1` before it meets that result.
        let scalars = [1.9f32, 1.9, 1.1].map(|value| Array::scalar(value).unwrap());
        for (path, expected) in [([(0, 1), (0, 1)], 3i32), ([(1, 2), (0, 1)], 2)] {
            let options = EinsumOptions::new()
                .with_path_strategy(EinsumPathStrategy::explicit(path))
                .with_accumulation_type(DataType::I32);
            assert_eq!(
                Array::einsum_with_options(&",,->".parse().unwrap(), scalars.iter(), &options),
                Ok(Array::scalar(expected).unwrap()),
            );
        }

        // An earlier result at the accumulation type meets the remaining input of a chain like inputs of different
        // element types meet, so an algorithm keeps the `2049` of that input, while the conversion to `f16` without
        // an algorithm rounds it to `2048`.
        let large_integers = Array::vector(vec![2049i16, -2048]).unwrap();
        let integer_ones = Array::vector(vec![1i16, 1]).unwrap();
        let chain = "i,i,i->".parse::<EinsumSpecification>().unwrap();
        let path = EinsumPathStrategy::explicit([(0, 1), (0, 1)]);
        let options = EinsumOptions::new()
            .with_precision(DotAlgorithmPreset::F32_F32_F32)
            .with_path_strategy(path.clone())
            .with_accumulation_type(DataType::F16);
        assert_eq!(
            Array::einsum_with_options(&chain, [&integer_ones, &integer_ones, &large_integers], &options),
            Ok(Array::scalar(f16::from_f32(1.0)).unwrap()),
        );
        let options = EinsumOptions::new().with_path_strategy(path).with_accumulation_type(DataType::F16);
        assert_eq!(
            Array::einsum_with_options(&chain, [&integer_ones, &integer_ones, &large_integers], &options),
            Ok(Array::scalar(f16::from_f32(0.0)).unwrap()),
        );

        // A numeric accumulation type counts the pairs of true Boolean inputs, because the inputs are converted to it
        // first.
        let booleans = Array::matrix(2, 2, vec![false, true, true, true]).unwrap();
        assert_eq!(
            Array::einsum_with_options(&"ij,jk->ik".parse().unwrap(), [&booleans, &booleans], &integer),
            Ok(Array::matrix(2, 2, vec![1i32, 1, 1, 2]).unwrap()),
        );
        assert_eq!(
            Array::einsum_with_options(&"ij->".parse().unwrap(), [&booleans], &integer),
            Ok(Array::scalar(3i32).unwrap()),
        );
        assert_eq!(
            Array::einsum_with_options(&"ij,jk,kl->il".parse().unwrap(), [&booleans, &booleans, &booleans], &integer),
            Ok(Array::matrix(2, 2, vec![1i32, 2, 2, 3]).unwrap()),
        );

        // A requested accumulation type takes the place of the promoted type of inputs of different element types.
        let integers = Array::vector(vec![1i32, 2]).unwrap();
        let floats = Array::vector(vec![1.5f32, 2.5]).unwrap();
        assert_eq!(
            Array::einsum_with_options(&"i,i->".parse().unwrap(), [&integers, &floats], &double),
            Ok(Array::scalar(6.5f64).unwrap()),
        );
    }

    #[test]
    fn test_einsum_with_options_precision() {
        // An algorithm converts integer and Boolean inputs to the types that it computes with, like in JAX.
        let integers = Array::vector(vec![1i32, 2]).unwrap();
        let algorithm = EinsumOptions::new().with_precision(DotAlgorithmPreset::F32_F32_F32);
        assert_eq!(
            Array::einsum_with_options(&"i,i->".parse().unwrap(), [&integers, &integers], &algorithm),
            Ok(Array::scalar(5i32).unwrap()),
        );
        let booleans = Array::vector(vec![true, true]).unwrap();
        assert_eq!(
            Array::einsum_with_options(&"i,i->".parse().unwrap(), [&booleans, &booleans], &algorithm),
            Ok(Array::scalar(true).unwrap()),
        );
        let double_algorithm = algorithm.clone().with_accumulation_type(DataType::F64);
        assert_eq!(
            Array::einsum_with_options(&"i,i->".parse().unwrap(), [&integers, &integers], &double_algorithm),
            Ok(Array::scalar(5.0f64).unwrap()),
        );

        // An algorithm contracts its inputs as they are and converts its result, so an accumulation type never
        // rounds them first and may be of any kind. The `i16` inputs below are exact at `f32`, while `2049` rounds
        // to `2048` at `f16`, which is what the conversion without an algorithm does. JAX computes the same values.
        let large_integers = Array::vector(vec![2049i16, -2048]).unwrap();
        let integer_ones = Array::vector(vec![1i16, 1]).unwrap();
        let specification = "i,i->".parse::<EinsumSpecification>().unwrap();
        let contract = |options: &EinsumOptions, accumulation_type: DataType| {
            let options = options.clone().with_accumulation_type(accumulation_type);
            Array::einsum_with_options(&specification, [&large_integers, &integer_ones], &options)
        };
        assert_eq!(contract(&algorithm, DataType::F16), Ok(Array::scalar(f16::from_f32(1.0)).unwrap()));
        assert_eq!(contract(&EinsumOptions::new(), DataType::F16), Ok(Array::scalar(f16::from_f32(0.0)).unwrap()));
        assert_eq!(contract(&algorithm, DataType::I8), Ok(Array::scalar(1i8).unwrap()));
        assert_eq!(contract(&algorithm, DataType::U8), Ok(Array::scalar(1u8).unwrap()));
        assert_eq!(contract(&algorithm, DataType::C64), Ok(Array::scalar(Complex::new(1.0f32, 0.0)).unwrap()));
        assert_eq!(contract(&algorithm, DataType::Boolean), Ok(Array::scalar(true).unwrap()));
        let fraction = Array::vector(vec![1.4140625f32]).unwrap();
        assert_eq!(
            Array::einsum_with_options(
                &specification,
                [&fraction, &fraction],
                &algorithm.clone().with_accumulation_type(DataType::C64),
            ),
            Ok(Array::scalar(Complex::new(1.4140625f32.powi(2), 0.0)).unwrap()),
        );

        // The same holds for inputs of different element types, which are converted to the types that the algorithm
        // computes with, where their promotion to `f16` would round them. An earlier result at the accumulation
        // type meets an input like that as well.
        let halves = Array::vector(vec![f16::from_f32(1.0), f16::from_f32(1.0)]).unwrap();
        assert_eq!(
            Array::einsum_with_options(&specification, [&large_integers, &halves], &algorithm),
            Ok(Array::scalar(f16::from_f32(1.0)).unwrap()),
        );
        assert_eq!(
            Array::einsum_with_options(&specification, [&large_integers, &halves], &EinsumOptions::new()),
            Ok(Array::scalar(f16::from_f32(0.0)).unwrap()),
        );
        assert_eq!(
            Array::einsum_with_options(
                &specification,
                [&halves, &large_integers],
                &algorithm.clone().with_accumulation_type(DataType::I32),
            ),
            Ok(Array::scalar(1i32).unwrap()),
        );

        // Each input is rounded like the algorithm rounds it before the two meet at a common type. The `i32` input
        // below rounds to `33816576` at `bf16`, whatever the element type of the other input is, where a direct
        // conversion to `f32` would keep `33685504`. JAX computes the same value.
        let wide = Array::vector(vec![33685505i32]).unwrap();
        let rounded = EinsumOptions::new()
            .with_precision(DotAlgorithmPreset::BF16_BF16_F32)
            .with_accumulation_type(DataType::F32);
        let others = [
            Array::vector(vec![1i32]).unwrap(),
            Array::vector(vec![1.0f32]).unwrap(),
            Array::vector(vec![bf16::from_f32(1.0)]).unwrap(),
            Array::vector(vec![f16::from_f32(1.0)]).unwrap(),
        ];
        for other in &others {
            for inputs in [[&wide, other], [other, &wide]] {
                assert_eq!(
                    Array::einsum_with_options(&specification, inputs, &rounded),
                    Ok(Array::scalar(33816576.0f32).unwrap()),
                    "{}",
                    other.r#type().data_type(),
                );
            }
        }
        let input_types = vec![ArrayType::new_static(DataType::I32, [1]), ArrayType::new_static(DataType::F32, [1])];
        let (_, program) = ArrayContext::trace(
            |inputs: Vec<DomainTracer<ArrayContext>>| {
                DomainTracer::<ArrayContext>::einsum_with_options(&specification, inputs.iter(), &rounded)
            },
            input_types,
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:i32[1], %1:f32[1] .
                let %2:bf16[1] = convert_element_type [data_type=bf16] %0
                    %3:f32[1] = convert_element_type [data_type=f32] %2
                    %4:f32[] = dot [
                        dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                        precision=bf16_bf16_f32,
                        accumulation_type=f32,
                    ] %3 %1
                in (%4)
            "}
            .trim_end(),
        );

        // A floating-point accumulation type is produced by the contraction itself. Every other one is converted
        // from the type that the algorithm accumulates at.
        let input_types = vec![ArrayType::new_static(DataType::I16, [2]); 2];
        let stage = |accumulation_type: DataType| {
            let options = algorithm.clone().with_accumulation_type(accumulation_type);
            let (_, program) = ArrayContext::trace(
                |inputs: Vec<DomainTracer<ArrayContext>>| {
                    DomainTracer::<ArrayContext>::einsum_with_options(&specification, inputs.iter(), &options)
                },
                input_types.clone(),
            )
            .unwrap();
            program.to_string()
        };
        assert_eq!(
            stage(DataType::F16),
            indoc! {"
                lambda %0:i16[2], %1:i16[2] .
                let %2:f16[] = dot [
                    dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                    precision=f32_f32_f32,
                    accumulation_type=f16,
                ] %0 %1
                in (%2)
            "}
            .trim_end(),
        );
        assert_eq!(
            stage(DataType::I8),
            indoc! {"
                lambda %0:i16[2], %1:i16[2] .
                let %2:f32[] = dot [
                    dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                    precision=f32_f32_f32,
                    accumulation_type=f32,
                ] %0 %1
                    %3:i8[] = convert_element_type [data_type=i8] %2
                in (%3)
            "}
            .trim_end(),
        );

        // A precision that the inputs do not support is rejected by the contraction.
        let complex = Array::vector(vec![Complex::new(1.5f32, 0.5), Complex::new(2.5f32, 0.25)]).unwrap();
        assert_eq!(
            Array::einsum_with_options(&specification, [&complex, &complex], &algorithm),
            Err(ProgramError::Type(TypeError::invalid(
                "`dot` algorithms require real or Boolean inputs but got `c64` and `c64`",
            ))),
        );

        // That also holds when the unsupported input meets an input of another element type, although the two are
        // converted before they are contracted. JAX discards the imaginary component of the complex input below.
        let reals = Array::vector(vec![1.0f32, 1.0]).unwrap();
        let mixed = ProgramError::Type(TypeError::invalid(
            "`einsum` algorithms require real or Boolean inputs but got `c64` and `f32`",
        ));
        assert_eq!(Array::einsum_with_options(&specification, [&complex, &reals], &algorithm), Err(mixed.clone()));
        let single_algorithm = algorithm.clone().with_accumulation_type(DataType::F32);
        assert_eq!(
            Array::einsum_with_options(&specification, [&complex, &reals], &single_algorithm),
            Err(mixed.clone()),
        );
        let input_types = [complex.r#type().into_owned(), reals.r#type().into_owned()];
        assert_eq!(specification.plan(&input_types, &single_algorithm).unwrap().output_type(), Err(mixed));

        // The `Any_F8` presets require 8-bit floating-point inputs, like in JAX.
        let single_vector = Array::vector(vec![1.5f32]).unwrap();
        let narrow_vector = single_vector.convert_element_type(DataType::F8E4M3FN).unwrap();
        let options = EinsumOptions::new()
            .with_precision(DotAlgorithmPreset::Any_F8_Any_F8_F32)
            .with_accumulation_type(DataType::F8E4M3FN);
        assert_eq!(
            Array::einsum_with_options(&specification, [&narrow_vector, &narrow_vector], &options),
            Array::scalar(2.25f32).unwrap().convert_element_type(DataType::F8E4M3FN),
        );
        let unsupported = ProgramError::Type(TypeError::invalid(
            "`einsum` algorithm preset `any_f8_any_f8_f32` requires 8-bit floating-point inputs but got `f32` and \
             `f8e4m3fn`",
        ));
        assert_eq!(
            Array::einsum_with_options(&specification, [&single_vector, &narrow_vector], &options),
            Err(unsupported.clone()),
        );
        let input_types = [single_vector.r#type().into_owned(), narrow_vector.r#type().into_owned()];
        assert_eq!(specification.plan(&input_types, &options).unwrap().output_type(), Err(unsupported));

        // Real inputs support a complex accumulation type with an algorithm in every path, including after a sum
        // and between earlier results, because only the output is converted to it. JAX computes the same values.
        let vector = Array::vector(vec![1.4140625f32, 0.5]).unwrap();
        let matrix = Array::matrix(2, 2, vec![1.4140625f32, 0.5, 2.0, 3.0]).unwrap();
        let options = EinsumOptions::new()
            .with_precision(DotAlgorithmPreset::F32_F32_F32)
            .with_accumulation_type(DataType::C64);
        let complex_scalar = |real: f32| Ok(Array::scalar(Complex::new(real, 0.0)).unwrap());
        let chain = options.clone().with_path_strategy(EinsumPathStrategy::explicit([(0, 1), (0, 1)]));
        assert_eq!(
            Array::einsum_with_options(&"i,i,i->".parse().unwrap(), [&vector, &vector, &vector], &chain),
            complex_scalar(2.9525208),
        );
        let pairs = options.clone().with_path_strategy(EinsumPathStrategy::explicit([(0, 1), (0, 1), (0, 1)]));
        assert_eq!(
            Array::einsum_with_options(&"i,i,i,i->".parse().unwrap(), [&vector; 4], &pairs),
            complex_scalar(4.060791),
        );
        let summed = options.with_path_strategy(EinsumPathStrategy::explicit([(1, 2), (0, 1)]));
        assert_eq!(
            Array::einsum_with_options(&"ij,j,j->".parse().unwrap(), [&matrix, &vector, &vector], &summed),
            complex_scalar(7.7016664),
        );
    }

    #[test]
    fn test_einsum_with_options_reductions() {
        // A path may reduce an input on its own before it is contracted, like the paths of `opt_einsum` with steps
        // of one position that JAX accepts. The reduction sums the labels that nothing else needs.
        let specification = "ij,k->k".parse::<EinsumSpecification>().unwrap();
        let inputs = [reference_input(0, &[2, 3]), reference_input(1, &[4])];
        let options = EinsumOptions::new().with_path_strategy(EinsumPathStrategy::Explicit(vec![
            EinsumPathStep::Reduction(0),
            EinsumPathStep::Contraction(0, 1),
        ]));
        assert_eq!(
            Array::einsum_with_options(&specification, inputs.iter(), &options),
            Array::einsum("ij,k->k", inputs.iter()),
        );
        let (_, program) = ArrayContext::trace(
            |inputs: Vec<DomainTracer<ArrayContext>>| {
                DomainTracer::<ArrayContext>::einsum_with_options(&specification, inputs.iter(), &options)
            },
            vec![ArrayType::new_static(DataType::F64, [2, 3]), ArrayType::new_static(DataType::F64, [4])],
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[2, 3], %1:f64[4] .
                let %2:f64[] = reduce [kind=sum, axes=[0, 1]] %0
                    %3:f64[4] = dot [
                        dimensions=(lhs_contracting=[], rhs_contracting=[], lhs_batching=[], rhs_batching=[]),
                    ] %1 %2
                in (%3)
            "}
            .trim_end(),
        );

        // Reductions also take diagonals, and a path may end with one.
        let specification = "iij,jk->k".parse::<EinsumSpecification>().unwrap();
        let inputs = [reference_input(0, &[2, 2, 3]), reference_input(1, &[3, 4])];
        for path in [
            vec![EinsumPathStep::Reduction(0), EinsumPathStep::Contraction(0, 1)],
            vec![EinsumPathStep::Reduction(1), EinsumPathStep::Reduction(0), EinsumPathStep::Contraction(1, 0)],
            vec![EinsumPathStep::Contraction(0, 1), EinsumPathStep::Reduction(0)],
        ] {
            let options = EinsumOptions::new().with_path_strategy(EinsumPathStrategy::Explicit(path.clone()));
            assert_eq!(
                Array::einsum_with_options(&specification, inputs.iter(), &options),
                Array::einsum("iij,jk->k", inputs.iter()),
                "{path:?}",
            );
        }
    }

    #[test]
    fn test_einsum_with_options_output_sharding() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("y", 2, MeshAxisType::Explicit).unwrap(),
        ])
        .unwrap();
        let sharding = |dimensions: Vec<ShardingDimension>| Sharding::new(mesh.clone(), dimensions).unwrap();

        // An einsum of more than one step over placed inputs runs inside a switch of the explicit axes of the mesh,
        // and its output receives the requested output sharding.
        let columns = sharding(vec![ShardingDimension::Replicated, ShardingDimension::sharded(["x"])]);
        let rows = sharding(vec![ShardingDimension::sharded(["x"]), ShardingDimension::Replicated]);
        let replicated = sharding(vec![ShardingDimension::Replicated; 2]);
        let inputs = [reference_input(0, &[4, 4]), reference_input(1, &[4, 4]), reference_input(2, &[4, 4])];
        let placed = [
            inputs[0].reshard(&columns).unwrap(),
            inputs[1].reshard(&rows).unwrap(),
            inputs[2].reshard(&replicated).unwrap(),
        ];
        let expected = Array::einsum("ij,jk,kl->il", inputs.iter()).unwrap();
        let options = EinsumOptions::new()
            .with_path_strategy(EinsumPathStrategy::Unoptimized)
            .with_output_sharding(replicated.clone());
        let output = Array::einsum_with_options(&"ij,jk,kl->il".parse().unwrap(), placed.iter(), &options).unwrap();
        assert_eq!(output.r#type().sharding(), Some(&replicated));
        assert_eq!(output.elements::<f64>().unwrap(), expected.elements::<f64>().unwrap());

        // The output of a transpose, of an einsum that returns its input, and of a kept diagonal is resharded to the
        // request.
        let square = reference_input(0, &[4, 4]);
        let matrix_sharding = sharding(vec![ShardingDimension::sharded(["y"]), ShardingDimension::sharded(["x"])]);
        let vector_sharding = sharding(vec![ShardingDimension::sharded(["x"])]);
        let matrix_options = EinsumOptions::new().with_output_sharding(matrix_sharding.clone());
        let transposed = Array::einsum_with_options(&"ij->ji".parse().unwrap(), [&square], &matrix_options).unwrap();
        assert_eq!(transposed.r#type().sharding(), Some(&matrix_sharding));
        assert_eq!(
            transposed.elements::<f64>().unwrap(),
            Array::einsum("ij->ji", [&square]).unwrap().elements::<f64>().unwrap(),
        );
        let identity = Array::einsum_with_options(&"ij->ij".parse().unwrap(), [&square], &matrix_options).unwrap();
        assert_eq!(identity.r#type().sharding(), Some(&matrix_sharding));
        assert_eq!(
            identity.elements::<f64>().unwrap(),
            Array::einsum("ij->ij", [&square]).unwrap().elements::<f64>().unwrap(),
        );
        let vector_options = EinsumOptions::new().with_output_sharding(vector_sharding.clone());
        let diagonal = Array::einsum_with_options(&"ii->i".parse().unwrap(), [&square], &vector_options).unwrap();
        assert_eq!(diagonal.r#type().sharding(), Some(&vector_sharding));
        assert_eq!(
            diagonal.elements::<f64>().unwrap(),
            Array::einsum("ii->i", [&square]).unwrap().elements::<f64>().unwrap(),
        );
    }

    #[test]
    fn test_einsum_composite_specification() {
        let function = einsum::<ArrayContext>("ij,jk,kl->il").unwrap();
        assert_eq!(function.specification().to_string(), "ij,jk,kl->il");
        let function = einsum_with_options::<ArrayContext>("ij,jk".parse().unwrap(), EinsumOptions::new()).unwrap();
        assert_eq!(function.specification().to_string(), "ij,jk");
    }

    #[test]
    fn test_einsum_composite_options() {
        let function = einsum::<ArrayContext>("ij,jk,kl->il").unwrap();
        assert_eq!(function.options(), &EinsumOptions::new());
        let options = EinsumOptions::new()
            .with_path_strategy(EinsumPathStrategy::Greedy)
            .with_accumulation_type(DataType::F32);
        let function = einsum_with_options::<ArrayContext>("ij,jk".parse().unwrap(), options.clone()).unwrap();
        assert_eq!(function.options(), &options);

        // A requested output sharding is part of the options.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding = Sharding::new(mesh, vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()]);
        let options = EinsumOptions::new().with_output_sharding(sharding.unwrap());
        let function = einsum_with_options::<ArrayContext>("ij,jk".parse().unwrap(), options.clone()).unwrap();
        assert_eq!(function.options(), &options);
    }

    #[test]
    fn test_einsum_composite_call() {
        // Calls agree with the capability, whether they go through the composite or contract inline.
        let cases: [(&str, &[&[usize]]); 8] = [
            ("ij,jk,kl->il", &[&[2, 3], &[3, 4], &[4, 2]]),
            ("bij,bjk->bki", &[&[2, 2, 3], &[2, 3, 4]]),
            ("ij,jk->ik", &[&[2, 3], &[3, 4]]),
            ("ii->i", &[&[3, 3]]),
            ("iij,jk,k->", &[&[3, 3, 2], &[2, 4], &[4]]),
            ("...ij,...j->...", &[&[2, 3, 4], &[4]]),
            ("i,j,k->kji", &[&[2], &[3], &[4]]),
            ("ij->ij", &[&[2, 3]]),
        ];
        for (subscripts, shapes) in cases {
            let function = einsum::<ArrayContext>(subscripts).unwrap();
            let inputs =
                shapes.iter().enumerate().map(|(index, shape)| reference_input(index, shape)).collect::<Vec<_>>();
            assert_eq!(function.call(inputs.clone()), Array::einsum(subscripts, inputs.iter()), "{subscripts}");
        }

        // One function serves inputs of different types, planning each type signature once.
        let function = einsum::<ArrayContext>("ij,jk,kl->il").unwrap();
        for shapes in [[[2, 3], [3, 4], [4, 2]], [[4, 2], [2, 5], [5, 3]], [[2, 3], [3, 4], [4, 2]]] {
            let inputs =
                shapes.iter().enumerate().map(|(index, shape)| reference_input(index, shape)).collect::<Vec<_>>();
            assert_eq!(function.call(inputs.clone()), Array::einsum("ij,jk,kl->il", inputs.iter()));
        }
        assert_eq!(function.plans.planned.lock().unwrap().len(), 2);

        // Options apply to the contractions of the body, so the exact `bf16` inputs below are contracted at `f32`
        // with an accumulation type and at `bf16` without one, which rounds the results further.
        let narrow = Array::matrix(1, 2, vec![bf16::from_f32(255.0), bf16::from_f32(0.5)]).unwrap();
        let options = EinsumOptions::new().with_accumulation_type(DataType::F32);
        let accumulated = einsum_with_options::<ArrayContext>("ij,kj,kl->il".parse().unwrap(), options).unwrap();
        assert_eq!(
            accumulated.call(vec![narrow.clone(); 3]),
            Ok(Array::matrix(1, 2, vec![16581439.0f32, 32512.625]).unwrap()),
        );
        let unaccumulated = einsum::<ArrayContext>("ij,kj,kl->il").unwrap();
        assert_eq!(
            unaccumulated.call(vec![narrow; 3]),
            Ok(Array::matrix(1, 2, vec![bf16::from_f32(16580608.0), bf16::from_f32(32512.0)]).unwrap()),
        );

        // A kept diagonal is converted like the input of a sum, as in the capability, so the complex diagonal below
        // loses its imaginary components before it is contracted.
        let diagonal =
            [Complex::new(1.0f32, 1.0), Complex::new(0.0, 0.0), Complex::new(0.0, 0.0), Complex::new(2.0, 1.0)];
        let complex_matrix = Array::matrix(2, 2, diagonal.to_vec()).unwrap();
        let complex_vector = Array::vector(vec![Complex::new(1.0f32, 1.0), Complex::new(2.0, 1.0)]).unwrap();
        let options = EinsumOptions::new().with_accumulation_type(DataType::F64);
        let function = einsum_with_options::<ArrayContext>("ii,i->".parse().unwrap(), options).unwrap();
        assert_eq!(function.call(vec![complex_matrix, complex_vector]), Ok(Array::scalar(5.0f64).unwrap()));

        // An algorithm that an input does not support is rejected, also when that input meets an input of another
        // element type.
        let complex = Array::vector(vec![Complex::new(1.5f32, 0.5), Complex::new(2.5f32, 0.25)]).unwrap();
        let reals = Array::vector(vec![1.0f32, 1.0]).unwrap();
        let options = EinsumOptions::new()
            .with_precision(DotAlgorithmPreset::F32_F32_F32)
            .with_accumulation_type(DataType::F32);
        let function = einsum_with_options::<ArrayContext>("i,i->".parse().unwrap(), options).unwrap();
        assert_eq!(
            function.call(vec![complex, reals]),
            Err(ProgramError::Type(TypeError::invalid(
                "`einsum` algorithms require real or Boolean inputs but got `c64` and `f32`",
            ))),
        );

        // Inputs that do not match the specification are rejected before the composite boundary.
        let function = einsum::<ArrayContext>("ij,jk,kl->il").unwrap();
        assert_eq!(
            function.call(vec![reference_input(0, &[2, 3])]),
            Err(ProgramError::Type(TypeError::invalid("`einsum` subscripts `ij,jk,kl->il` have 3 inputs but got 1"))),
        );
    }

    #[test]
    fn test_einsum_composite_call_staging() {
        // Each call of a plan with multiple steps stages one named composite whose body is the decomposition, and
        // calls with equal input types share one body.
        let function = einsum::<ArrayContext>("ij,jk,kl->il").unwrap();
        let matrix_type = ArrayType::new_static(DataType::F64, [2, 2]);
        let (_, program) = ArrayContext::trace(
            |inputs: Vec<DomainTracer<ArrayContext>>| {
                let first = function.call(inputs.clone())?;
                function.call(vec![first, inputs[1].clone(), inputs[2].clone()])
            },
            vec![matrix_type.clone(), matrix_type.clone(), matrix_type],
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[2, 2], %1:f64[2, 2], %2:f64[2, 2] .
                let %3:f64[2, 2] = composite [
                    key=\"ryft.einsum.v1 {inputs = [[105, 106], [106, 107], [107, 108]], output = some([105, 108]), \
                    path = [0], accumulation_type = none, precision = [0, 0, 0], output_sharding = none}\",
                ] %0 %1 %2 [
                    primal=^0={
                        lambda %0:f64[2, 2], %1:f64[2, 2], %2:f64[2, 2] .
                        let %3:f64[2, 2] = dot [
                            dimensions=(lhs_contracting=[0], rhs_contracting=[1], lhs_batching=[], rhs_batching=[]),
                        ] %1 %0
                            %4:f64[2, 2] = dot [
                                dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                            ] %3 %2
                        in (%4)
                    },
                ]
                    %4:f64[2, 2] = composite [
                        key=\"ryft.einsum.v1 {inputs = [[105, 106], [106, 107], [107, 108]], \
                        output = some([105, 108]), path = [0], accumulation_type = none, precision = [0, 0, 0], \
                        output_sharding = none}\",
                    ] %3 %1 %2 [
                        primal=^0,
                    ]
                in (%4)
            "}
            .trim_end(),
        );
        let inputs = vec![reference_input(0, &[2, 2]), reference_input(1, &[2, 2]), reference_input(2, &[2, 2])];
        let first = Array::einsum("ij,jk,kl->il", inputs.iter()).unwrap();
        assert_eq!(program.interpret(inputs.clone()), Array::einsum("ij,jk,kl->il", [&first, &inputs[1], &inputs[2]]));

        // A plan that stages one instruction contracts inline. That includes an empty diagonal, which is a reshape.
        let function = einsum::<ArrayContext>("ii->i").unwrap();
        let (_, program) = ArrayContext::trace(
            |inputs: Vec<DomainTracer<ArrayContext>>| function.call(inputs),
            vec![ArrayType::new_static(DataType::F64, [0, 0])],
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[0, 0] .
                let %1:f64[0] = reshape [shape=[0]] %0
                in (%1)
            "}
            .trim_end(),
        );
        let function = einsum::<ArrayContext>("ij,jk->ik").unwrap();
        let (_, program) = ArrayContext::trace(
            |inputs: Vec<DomainTracer<ArrayContext>>| function.call(inputs),
            vec![ArrayType::new_static(DataType::F64, [2, 3]), ArrayType::new_static(DataType::F64, [3, 4])],
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[2, 3], %1:f64[3, 4] .
                let %2:f64[2, 4] = dot [
                    dimensions=(lhs_contracting=[1], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                ] %0 %1
                in (%2)
            "}
            .trim_end(),
        );

        // The same function stages a composite for input types whose plan has more than one step, like the ones
        // below, where the contracted label broadcasts.
        let (_, program) = ArrayContext::trace(
            |inputs: Vec<DomainTracer<ArrayContext>>| function.call(inputs),
            vec![ArrayType::new_static(DataType::F64, [2, 3]), ArrayType::new_static(DataType::F64, [1, 4])],
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[2, 3], %1:f64[1, 4] .
                let %2:f64[2, 4] = composite [
                    key=\"ryft.einsum.v1 {inputs = [[105, 106], [106, 107]], output = some([105, 107]), path = [0], \
                    accumulation_type = none, precision = [0, 0, 0], output_sharding = none}\",
                ] %0 %1 [
                    primal={
                        lambda %0:f64[2, 3], %1:f64[1, 4] .
                        let %2:f64[4] = reshape [shape=[4]] %1
                            %3:f64[2] = reduce [kind=sum, axes=[1]] %0
                            %4:f64[2, 4] = dot [
                                dimensions=(lhs_contracting=[], rhs_contracting=[], lhs_batching=[], rhs_batching=[]),
                            ] %3 %2
                        in (%4)
                    },
                ]
                in (%2)
            "}
            .trim_end(),
        );

        // Inputs with a dynamic extent stage the masked sum of a diagonal inline and in the body of a composite.
        let dynamic_extent = Dimension::Dynamic(DimensionVariable::new("n", DimensionBounds::new(1, Some(8)).unwrap()));
        let batched_type = ArrayType::new(DataType::F64, Shape::new(vec![dynamic_extent.clone(), 2.into(), 2.into()]));
        let vector_type = ArrayType::new(DataType::F64, Shape::new(vec![dynamic_extent, 2.into()]));
        let function = einsum::<ArrayContext>("bii,bi->b").unwrap();
        let (_, program) = ArrayContext::trace(
            |inputs: Vec<DomainTracer<ArrayContext>>| {
                let diagonal = Einsum::einsum("bii->bi", [&inputs[0]])?;
                function.call(vec![inputs[0].clone(), diagonal])
            },
            vec![batched_type, vector_type],
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[n, 2, 2], %1:f64[n, 2] .
                let %2:i64[n, 2, 2] = iota_like [dimension=2, data_type=i64] %0
                    %3:i64[n, 2, 2] = iota_like [dimension=1, data_type=i64] %0
                    %4:bool[n, 2, 2] = compare [direction=Equal] %2 %3
                    %5:f64[n, 2, 2] = zero_like %0
                    %6:f64[n, 2, 2] = select %4 %0 %5
                    %7:f64[n, 2] = reduce [kind=sum, axes=[1]] %6
                    %8:f64[n] = composite [
                        key=\"ryft.einsum.v1 {inputs = [[98, 105, 105], [98, 105]], output = some([98]), path = [0], \
                        accumulation_type = none, precision = [0, 0, 0], output_sharding = none}\",
                    ] %0 %7 [
                        primal={
                            lambda %0:f64[n, 2, 2], %1:f64[n, 2] .
                            let %2:i64[n, 2, 2] = iota_like [dimension=2, data_type=i64] %0
                                %3:i64[n, 2, 2] = iota_like [dimension=1, data_type=i64] %0
                                %4:bool[n, 2, 2] = compare [direction=Equal] %2 %3
                                %5:f64[n, 2, 2] = zero_like %0
                                %6:f64[n, 2, 2] = select %4 %0 %5
                                %7:f64[n, 2] = reduce [kind=sum, axes=[1]] %6
                                %8:f64[n] = dot [
                                    dimensions=(lhs_contracting=[1], rhs_contracting=[1], lhs_batching=[0], rhs_batching=[0]),
                                ] %7 %1
                            in (%8)
                        },
                    ]
                in (%8)
            "}
            .trim_end(),
        );
        let batched = reference_input(0, &[3, 2, 2]);
        let diagonal = Array::einsum("bii->bi", [&batched]).unwrap();
        assert_eq!(
            program.interpret(vec![batched.clone(), reference_input(1, &[3, 2])]),
            Array::einsum("bii,bi->b", [&batched, &diagonal]),
        );
    }

    #[test]
    fn test_einsum_composite_call_output_sharding() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("y", 2, MeshAxisType::Explicit).unwrap(),
        ])
        .unwrap();
        let sharding = |dimensions: Vec<ShardingDimension>| Sharding::new(mesh.clone(), dimensions).unwrap();

        // A composite describes the request in its key, so its calls receive it too, and its body runs inside a
        // switch of the explicit axes of the mesh like the plan does.
        let input_sharding = sharding(vec![
            ShardingDimension::sharded(["x"]),
            ShardingDimension::Replicated,
            ShardingDimension::sharded(["y"]),
        ]);
        let input_type = ArrayType::new_static(DataType::F64, [2, 4, 6]).with_sharding(input_sharding).unwrap();
        let sum_sharding = sharding(vec![ShardingDimension::sharded(["x"]), ShardingDimension::sharded(["y"])]);
        let options = EinsumOptions::new().with_output_sharding(sum_sharding.clone());
        let function = einsum_with_options::<ArrayContext>("ijk,jl,l->ik".parse().unwrap(), options.clone()).unwrap();
        let input_types = vec![
            input_type.clone(),
            ArrayType::new_static(DataType::F64, [4, 3]),
            ArrayType::new_static(DataType::F64, [3]),
        ];
        let (output_type, program) =
            ArrayContext::trace(|inputs: Vec<DomainTracer<ArrayContext>>| function.call(inputs), input_types.clone())
                .unwrap();
        assert_eq!(
            output_type,
            ArrayType::new_static(DataType::F64, [2, 6]).with_sharding(sum_sharding.clone()).unwrap(),
        );
        let plan = "ijk,jl,l->ik".parse::<EinsumSpecification>().unwrap().plan(&input_types, &options).unwrap();
        assert_eq!(plan.output_type(), Ok(output_type.clone()));
        let switched_input = "{mesh<['x'=2:auto, 'y'=2:auto]>, [{}, {}, {}]}";
        let switched_output = "{mesh<['x'=2:auto, 'y'=2:auto]>, [{}, {}]}";
        assert_eq!(
            program.to_string(),
            formatdoc! {"
                lambda %0:{input_type}, %1:f64[4, 3], %2:f64[3] .
                let %3:{output_type} = composite [
                    key=\"ryft.einsum.v1 {{inputs = [[105, 106, 107], [106, 108], [108]], output = some([105, 107]), \
                    path = [0], accumulation_type = none, precision = [0, 0, 0], output_sharding = some([123, 109, \
                    101, 115, 104, 60, 91, 39, 120, 39, 61, 50, 58, 101, 120, 112, 108, 105, 99, 105, 116, 44, 32, 39, \
                    121, 39, 61, 50, 58, 101, 120, 112, 108, 105, 99, 105, 116, 93, 62, 44, 32, 91, 123, 39, 120, 39, \
                    125, 44, 32, 123, 39, 121, 39, 125, 93, 125])}}\",
                ] %0 %1 %2 [
                    primal={{
                        lambda %0:{input_type}, %1:f64[4, 3], %2:f64[3] .
                        let %3:f64[2, 4, 6][sharding={switched_input}] = reshard [sharding={switched_input}] %0
                            %4:f64[4] = dot [
                                dimensions=(lhs_contracting=[1], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                            ] %1 %2
                            %5:f64[2, 6][sharding={switched_output}] = dot [
                                dimensions=(lhs_contracting=[1], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                            ] %3 %4
                            %6:{output_type} = reshard [sharding={sum_sharding}] %5
                        in (%6)
                    }},
                ]
                in (%3)
            "}
            .trim_end(),
        );

        // Placed values that call the composite of an einsum of more than one step get the requested sharding.
        let columns = sharding(vec![ShardingDimension::Replicated, ShardingDimension::sharded(["x"])]);
        let rows = sharding(vec![ShardingDimension::sharded(["x"]), ShardingDimension::Replicated]);
        let replicated = sharding(vec![ShardingDimension::Replicated; 2]);
        let inputs = [reference_input(0, &[4, 4]), reference_input(1, &[4, 4]), reference_input(2, &[4, 4])];
        let placed = [
            inputs[0].reshard(&columns).unwrap(),
            inputs[1].reshard(&rows).unwrap(),
            inputs[2].reshard(&replicated).unwrap(),
        ];
        let expected = Array::einsum("ij,jk,kl->il", inputs.iter()).unwrap();
        let options = EinsumOptions::new()
            .with_path_strategy(EinsumPathStrategy::Unoptimized)
            .with_output_sharding(replicated.clone());
        let function = einsum_with_options::<ArrayContext>("ij,jk,kl->il".parse().unwrap(), options).unwrap();
        let output = function.call(placed.to_vec()).unwrap();
        assert_eq!(output.r#type().sharding(), Some(&replicated));
        assert_eq!(output.elements::<f64>().unwrap(), expected.elements::<f64>().unwrap());
    }

    #[test]
    fn test_einsum_composite_call_manual_variation() {
        // Manual variation is aligned before the composite boundary, so the body receives inputs that vary alike.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let varying = Sharding::replicated(mesh.clone(), 2).with_varying_manual_axes(["x"]).unwrap();
        let placed = Sharding::replicated(mesh.clone(), 2);
        let lhs_type = ArrayType::new_static(DataType::F64, [2, 3]).with_sharding(varying.clone()).unwrap();
        let middle_type = ArrayType::new_static(DataType::F64, [3, 4]);
        let rhs_type = ArrayType::new_static(DataType::F64, [4, 2]);
        let placed_middle_type = middle_type.clone().with_sharding(placed.clone()).unwrap();
        let varying_middle_type = middle_type.clone().with_sharding(varying.clone()).unwrap();
        let placed_rhs_type = rhs_type.clone().with_sharding(placed).unwrap();
        let varying_rhs_type = rhs_type.clone().with_sharding(varying.clone()).unwrap();
        let output_type = ArrayType::new_static(DataType::F64, [2, 2]).with_sharding(varying).unwrap();
        let function = einsum::<ArrayContext>("ij,jk,kl->il").unwrap();
        let (outputs, program) = DomainTracingContext::<ArrayContext>::trace_with_named_axes(
            |inputs| Ok(vec![function.call(inputs)?]),
            vec![lhs_type.clone(), middle_type.clone(), rhs_type.clone()],
            vec![("x".to_string(), NamedAxis::Mesh { mesh, axis: 0, size: 2, checks_manual_variation: true })],
        )
        .unwrap();
        assert_eq!(outputs, vec![output_type.clone()]);
        assert_eq!(
            program.to_string(),
            formatdoc! {"
                lambda %0:{lhs_type}, %1:{middle_type}, %2:{rhs_type} .
                let %3:{placed_middle_type} = broadcast [
                    output_type={placed_middle_type},
                    output_axes=[0, 1],
                ] %1
                    %4:{varying_middle_type} = parallel_vary [axis_name=\"x\"] %3
                    %5:{placed_rhs_type} = broadcast [
                        output_type={placed_rhs_type},
                        output_axes=[0, 1],
                    ] %2
                    %6:{varying_rhs_type} = parallel_vary [axis_name=\"x\"] %5
                    %7:{output_type} = composite [
                        key=\"ryft.einsum.v1 {{inputs = [[105, 106], [106, 107], [107, 108]], \
                        output = some([105, 108]), path = [0], accumulation_type = none, precision = [0, 0, 0], \
                        output_sharding = none}}\",
                    ] %0 %4 %6 [
                        primal={{
                            lambda %0:{lhs_type}, %1:{varying_middle_type}, %2:{varying_rhs_type} .
                            let %3:{lhs_type} = dot [
                                dimensions=(lhs_contracting=[0], rhs_contracting=[1], lhs_batching=[], rhs_batching=[]),
                            ] %2 %1
                                %4:{output_type} = dot [
                                    dimensions=(lhs_contracting=[1], rhs_contracting=[1], lhs_batching=[], rhs_batching=[]),
                                ] %0 %3
                            in (%4)
                        }},
                    ]
                in (%7)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_einsum_composite_call_partial_evaluation() {
        let function = einsum::<ArrayContext>("ij,jk,kl->il").unwrap();
        let matrix_type = ArrayType::new_static(DataType::F64, [2, 2]);
        let (_, program) = ArrayContext::trace(
            |inputs: Vec<DomainTracer<ArrayContext>>| function.call(inputs).map(|output| vec![output]),
            vec![matrix_type.clone(), matrix_type.clone(), matrix_type.clone()],
        )
        .unwrap();
        let inputs = vec![reference_input(0, &[2, 2]), reference_input(1, &[2, 2]), reference_input(2, &[2, 2])];
        let expected = function.call(inputs.clone()).unwrap();

        // Known inputs fold the whole call.
        let known = program
            .partially_evaluate(&inputs.iter().cloned().map(PartialValue::Known).collect::<Vec<_>>())
            .unwrap();
        assert_eq!(
            known.program().to_string(),
            indoc! {"
                lambda  .
                in ()
            "}
            .trim_end(),
        );
        assert_eq!(known.outputs(), &[PartialEvaluationOutput::Known(expected.clone())]);

        // One unknown input keeps the call residual, with its known inputs as constants.
        let unknown = program
            .partially_evaluate(&[
                PartialValue::Unknown(matrix_type),
                PartialValue::Known(inputs[1].clone()),
                PartialValue::Known(inputs[2].clone()),
            ])
            .unwrap();
        assert_eq!(unknown.outputs(), &[PartialEvaluationOutput::Unknown(0)]);
        assert_eq!(
            unknown.program().to_string(),
            indoc! {"
                lambda %0:f64[2, 2], %1:f64[2, 2], %2:f64[2, 2] .
                let %3:f64[2, 2] = composite [
                    key=\"ryft.einsum.v1 {inputs = [[105, 106], [106, 107], [107, 108]], output = some([105, 108]), \
                    path = [0], accumulation_type = none, precision = [0, 0, 0], output_sharding = none}\",
                ] %0 %1 %2 [
                    primal={
                        lambda %0:f64[2, 2], %1:f64[2, 2], %2:f64[2, 2] .
                        let %3:f64[2, 2] = dot [
                            dimensions=(lhs_contracting=[0], rhs_contracting=[1], lhs_batching=[], rhs_batching=[]),
                        ] %1 %0
                            %4:f64[2, 2] = dot [
                                dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                            ] %3 %2
                        in (%4)
                    },
                ]
                in (%3)
            "}
            .trim_end(),
        );
        assert_eq!(unknown.interpret(&EagerContext::new(), &[inputs[0].clone()]), Ok(vec![expected]));
    }

    #[test]
    fn test_einsum_composite_call_batching() {
        // Batching batches the body structurally, with a mapped input next to replicated ones.
        let function = einsum::<ArrayContext>("ij,jk,k->i").unwrap();
        let lhs = reference_input(0, &[2, 2, 3]);
        let rhs = reference_input(1, &[3, 4]);
        let vector = reference_input(2, &[4]);
        assert_eq!(
            batch(
                |(lhs, rhs, vector)| function.call(vec![lhs, rhs, vector]),
                (lhs.clone(), rhs.clone(), vector.clone()),
                (BatchAxis::new(0), BatchAxis::replicated(), BatchAxis::replicated()),
                BatchAxis::new(0),
                None,
            )
            .unwrap(),
            Array::einsum("bij,jk,k->bi", [&lhs, &rhs, &vector]).unwrap(),
        );

        // Differentiation commutes with batching.
        let after_batch = differentiate_at(lhs.clone())
            .with_captures((rhs.clone(), vector.clone()))
            .gradient(|lhs, (rhs, vector)| {
                batch(
                    |(lhs, rhs, vector)| function.call(vec![lhs, rhs, vector]),
                    (lhs, rhs, vector),
                    (BatchAxis::new(0), BatchAxis::replicated(), BatchAxis::replicated()),
                    BatchAxis::new(0),
                    None,
                )?
                .einsum_with("bi->", [])
            })
            .unwrap();
        let before_batch = batch(
            |(lhs, rhs, vector)| {
                differentiate_at(lhs)
                    .with_captures((rhs, vector))
                    .gradient(|lhs, (rhs, vector)| function.call(vec![lhs, rhs, vector])?.einsum_with("i->", []))
                    .map_err(ProgramError::from)
            },
            (lhs, rhs.clone(), vector.clone()),
            (BatchAxis::new(0), BatchAxis::replicated(), BatchAxis::replicated()),
            BatchAxis::new(0),
            None,
        )
        .unwrap();
        let ones = Array::from_elements(ArrayType::new_static(DataType::F64, [2, 2]), &[1.0f64; 4]).unwrap();
        let expected = Array::einsum("bi,jk,k->bij", [&ones, &rhs, &vector]).unwrap();
        assert_eq!(after_batch, expected);
        assert_eq!(before_batch, expected);
    }

    #[test]
    fn test_einsum_composite_call_differentiation() {
        // The tangent with respect to one input is the einsum of that tangent, derived from the body.
        let function = &einsum::<ArrayContext>("ij,jk,k->i").unwrap();
        let lhs = reference_input(0, &[2, 3]);
        let rhs = reference_input(1, &[3, 4]);
        let vector = reference_input(2, &[4]);
        let tangent = reference_input(3, &[2, 3]);
        assert_eq!(
            differentiate_at(lhs.clone())
                .with_captures((rhs.clone(), vector.clone()))
                .jvp(tangent.clone(), |lhs, (rhs, vector)| function.call(vec![lhs, rhs, vector])),
            Ok((
                Array::einsum("ij,jk,k->i", [&lhs, &rhs, &vector]).unwrap(),
                Array::einsum("ij,jk,k->i", [&tangent, &rhs, &vector]).unwrap(),
            )),
        );

        // Reverse mode transposes the derived tangent program, including the diagonal of a repeated label.
        let function = &einsum::<ArrayContext>("iij,jk,k->").unwrap();
        check_gradient!(
            |input| function.call(vec![
                input.clone(),
                input.einsum_with("iij->ij", [])?,
                input.einsum_with("iij->j", [])?,
            ]),
            at = reference_input(0, &[3, 3, 3]),
            step = 1e-4,
            tolerance = 1e-5,
        );

        // Second derivatives differentiate the derived rules again.
        let function = &einsum::<ArrayContext>("i,ij,j->").unwrap();
        let matrix = reference_input(1, &[3, 3]);
        let hessian_vector_product = differentiate_at(reference_input(0, &[3]))
            .with_captures(matrix.clone())
            .jvp(reference_input(2, &[3]), |vector, matrix| {
                differentiate_at(vector)
                    .with_captures(matrix)
                    .gradient(|vector, matrix| function.call(vec![vector.clone(), matrix, vector]))
                    .map_err(ProgramError::from)
            })
            .unwrap()
            .1;
        let tangent = reference_input(2, &[3]);
        let expected = Array::einsum("ij,j->i", [&matrix, &tangent])
            .unwrap()
            .add(&Array::einsum("ji,j->i", [&matrix, &tangent]).unwrap())
            .unwrap();
        assert_eq!(hessian_vector_product, expected);
    }

    #[test]
    fn test_global_einsum() {
        // The subscripts are parsed when the function is created, and the function has the default options.
        let function = einsum::<ArrayContext>("ij , jk -> ik").unwrap();
        assert_eq!(function.specification(), &"ij,jk->ik".parse::<EinsumSpecification>().unwrap());
        assert_eq!(function.options(), &EinsumOptions::new());

        // Invalid subscripts are rejected when the function is created.
        assert_eq!(
            einsum::<ArrayContext>("ij,jk->ik->i").err(),
            Some(ProgramError::Type(TypeError::invalid(
                "`einsum` subscripts must contain at most one `->`, after all of the inputs",
            ))),
        );
    }

    #[test]
    fn test_global_einsum_with_options() {
        let specification = "ij,jk".parse::<EinsumSpecification>().unwrap();
        let options = EinsumOptions::new()
            .with_path_strategy(EinsumPathStrategy::Greedy)
            .with_accumulation_type(DataType::F32);
        let function = einsum_with_options::<ArrayContext>(specification.clone(), options.clone()).unwrap();
        assert_eq!(function.specification(), &specification);
        assert_eq!(function.options(), &options);
    }

    #[test]
    fn test_global_einsum_with_options_composite_key() {
        let key = |subscripts: &str, options: EinsumOptions| {
            let specification = subscripts.parse::<EinsumSpecification>().unwrap();
            let input_types = specification
                .inputs()
                .iter()
                .map(|labels| {
                    let rank = labels.iter().filter(|label| matches!(label, EinsumLabel::Named(_))).count();
                    ArrayType::new_static(DataType::F32, vec![2; rank])
                })
                .collect::<Vec<_>>();
            let function = einsum_with_options::<ArrayContext>(specification, options).unwrap();
            // Call the underlying composite so that einsums of one instruction also retain their key.
            let (_, program) = ArrayContext::trace(
                |inputs: Vec<DomainTracer<ArrayContext>>| function.composite.call(inputs),
                input_types,
            )
            .unwrap();
            assert_eq!(program.instructions().len(), 1);
            let ArrayOperation::Composite(operation) = program.instructions()[0].operation() else {
                panic!("expected a named einsum composite");
            };
            operation.key().unwrap().clone()
        };
        assert_eq!(
            key("ij,jk->ik", EinsumOptions::new()).to_string(),
            "ryft.einsum.v1 {inputs = [[105, 106], [106, 107]], output = some([105, 107]), path = [0], \
             accumulation_type = none, precision = [0, 0, 0], output_sharding = none}",
        );
        assert_eq!(
            key(
                "...i,i",
                EinsumOptions::new()
                    .with_path_strategy(EinsumPathStrategy::explicit([(0, 1)]))
                    .with_accumulation_type(DataType::F32)
                    .with_precision(DotAlgorithmPreset::BF16_BF16_F32),
            )
            .to_string(),
            "ryft.einsum.v1 {inputs = [[-1, 105], [105]], output = none, path = [4, [0, 1]], \
             accumulation_type = some(f32), precision = [2, 7], output_sharding = none}",
        );
        assert_eq!(
            key(
                "ij,jk",
                EinsumOptions::new().with_precision(
                    DotAlgorithm::new(DataType::BF16, DataType::BF16, DataType::F32)
                        .with_component_counts(1, 2)
                        .with_primitive_operation_count(3)
                        .with_imprecise_accumulation(true),
                ),
            )
            .to_string(),
            "ryft.einsum.v1 {inputs = [[105, 106], [106, 107]], output = none, path = [0], accumulation_type = none, \
             precision = [1, bf16, bf16, f32, 1, 2, 3, true], output_sharding = none}",
        );

        // Equal specifications and options have equal keys, and every difference in them changes the key.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding = |dimension: ShardingDimension| {
            Sharding::new(mesh.clone(), vec![dimension, ShardingDimension::Replicated]).unwrap()
        };
        assert_eq!(key("ij,jk->ik", EinsumOptions::new()), key("ij , jk -> ik", EinsumOptions::new()));
        let keys = [
            key("ij,jk->ik", EinsumOptions::new()),
            key("ij,jk", EinsumOptions::new()),
            key("ij,jk->ki", EinsumOptions::new()),
            key("ij,jk->ik", EinsumOptions::new().with_path_strategy(EinsumPathStrategy::AutoHighQuality)),
            key("ij,jk->ik", EinsumOptions::new().with_path_strategy(EinsumPathStrategy::Optimal)),
            key("ij,jk->ik", EinsumOptions::new().with_path_strategy(EinsumPathStrategy::DynamicProgramming)),
            key("ij,jk->ik", EinsumOptions::new().with_path_strategy(EinsumPathStrategy::Branch(None))),
            key("ij,jk->ik", EinsumOptions::new().with_path_strategy(EinsumPathStrategy::Branch(Some(2)))),
            key("ij,jk->ik", EinsumOptions::new().with_path_strategy(EinsumPathStrategy::Greedy)),
            key("ij,jk->ik", EinsumOptions::new().with_path_strategy(EinsumPathStrategy::RandomGreedy(32))),
            key("ij,jk->ik", EinsumOptions::new().with_path_strategy(EinsumPathStrategy::RandomGreedy(128))),
            key("ij,jk->ik", EinsumOptions::new().with_path_strategy(EinsumPathStrategy::Unoptimized)),
            key("ij,jk->ik", EinsumOptions::new().with_path_strategy(EinsumPathStrategy::explicit([(0, 1)]))),
            key("ij,jk->ik", EinsumOptions::new().with_path_strategy(EinsumPathStrategy::explicit([(1, 0)]))),
            key(
                "ij,jk->ik",
                EinsumOptions::new().with_path_strategy(EinsumPathStrategy::Explicit(vec![
                    EinsumPathStep::Reduction(1),
                    EinsumPathStep::Reduction(0),
                    EinsumPathStep::Contraction(0, 1),
                ])),
            ),
            key("ij,jk->ik", EinsumOptions::new().with_accumulation_type(DataType::F64)),
            key("ij,jk->ik", EinsumOptions::new().with_precision(DotAlgorithmPreset::F32_F32_F32)),
            key("ij,jk->ik", EinsumOptions::new().with_output_sharding(sharding(ShardingDimension::sharded(["x"])))),
            key("ij,jk->ik", EinsumOptions::new().with_output_sharding(sharding(ShardingDimension::Replicated))),
        ];
        for (index, first) in keys.iter().enumerate() {
            for second in &keys[index + 1..] {
                assert_ne!(first, second);
            }
        }

        // A requested output sharding is encoded by the code points of its rendering.
        assert_eq!(
            key("ij,jk->ik", EinsumOptions::new().with_output_sharding(sharding(ShardingDimension::sharded(["x"]))))
                .to_string(),
            "ryft.einsum.v1 {inputs = [[105, 106], [106, 107]], output = some([105, 107]), path = [0], \
             accumulation_type = none, precision = [0, 0, 0], output_sharding = some([123, 109, 101, 115, 104, 60, 91, \
             39, 120, 39, 61, 50, 58, 101, 120, 112, 108, 105, 99, 105, 116, 93, 62, 44, 32, 91, 123, 39, 120, 39, 125, \
             44, 32, 123, 125, 93, 125])}",
        );
    }

    #[test]
    fn test_einsum_plans_planned() {
        let plans = EinsumPlans {
            specification: "ij,jk,kl->il".parse().unwrap(),
            options: EinsumOptions::new(),
            planned: Mutex::new(VecDeque::new()),
        };
        let input_types = |extent: usize| {
            vec![
                ArrayType::new_static(DataType::F64, [extent + 1, 3]),
                ArrayType::new_static(DataType::F64, [3, 4]),
                ArrayType::new_static(DataType::F64, [4, 2]),
            ]
        };

        // A type signature is planned once, and its plan carries the output type and the instruction count.
        let first = plans.planned(&input_types(1)).unwrap();
        assert!(Arc::ptr_eq(&first, &plans.planned(&input_types(1)).unwrap()));
        assert_eq!(first.plan.path(), steps(&[(1, 2), (0, 1)]));
        assert_eq!(first.output_type, ArrayType::new_static(DataType::F64, [2, 2]));
        assert_eq!(first.instruction_count, 2);

        // The oldest signature is evicted once the capacity is exceeded.
        for extent in 2..=EinsumPlans::CAPACITY {
            plans.planned(&input_types(extent)).unwrap();
        }
        assert_eq!(plans.planned.lock().unwrap().len(), EinsumPlans::CAPACITY);
        assert!(Arc::ptr_eq(&first, &plans.planned(&input_types(1)).unwrap()));
        plans.planned(&input_types(EinsumPlans::CAPACITY + 1)).unwrap();
        assert_eq!(plans.planned.lock().unwrap().len(), EinsumPlans::CAPACITY);
        assert!(!Arc::ptr_eq(&first, &plans.planned(&input_types(1)).unwrap()));

        // Planning errors are returned and not kept.
        assert_eq!(
            plans.planned(&input_types(1)[..2]).err(),
            Some(ProgramError::Type(TypeError::invalid("`einsum` subscripts `ij,jk,kl->il` have 3 inputs but got 2"))),
        );
        assert_eq!(plans.planned.lock().unwrap().len(), EinsumPlans::CAPACITY);
    }

    #[test]
    fn test_path_search_assess() {
        // The same pair keeps its shared label while another input needs it, but contracts it away afterwards.
        // Both the result labels and the cost must survive a cache lookup in either assessment order.
        let inputs = vec![BTreeSet::from(['a']); 3];
        let output = BTreeSet::new();
        let sizes = BTreeMap::from([('a', 3)]);
        let pair = BTreeSet::from([0, 1]);
        let triple = BTreeSet::from([0, 1, 2]);
        let mut search = PathSearch::new(&inputs, &output, &sizes);
        assert_eq!(search.assess(&pair, 0, 1), (BTreeSet::new(), 6));
        assert_eq!(search.assess(&triple, 0, 1), (BTreeSet::from(['a']), 3));
        assert_eq!(search.assess(&pair, 0, 1), (BTreeSet::new(), 6));
        assert_eq!(search.result_cache.len(), 2);

        let mut search = PathSearch::new(&inputs, &output, &sizes);
        assert_eq!(search.assess(&triple, 0, 1), (BTreeSet::from(['a']), 3));
        assert_eq!(search.assess(&pair, 0, 1), (BTreeSet::new(), 6));
        assert_eq!(search.assess(&triple, 0, 1), (BTreeSet::from(['a']), 3));
        assert_eq!(search.result_cache.len(), 2);
    }

    #[test]
    fn test_einsum_symbol() {
        // The symbols are the ASCII letters and then the Unicode characters from `À` on.
        assert_eq!(einsum_symbol(0), Some('a'));
        assert_eq!(einsum_symbol(25), Some('z'));
        assert_eq!(einsum_symbol(26), Some('A'));
        assert_eq!(einsum_symbol(51), Some('Z'));
        assert_eq!(einsum_symbol(52), Some('À'));

        // Every index has its own symbol, including across the surrogate code points, which are skipped.
        assert_eq!(einsum_symbol(55155), Some('\u{D7FF}'));
        assert_eq!(einsum_symbol(55156), Some('\u{E000}'));
        assert_eq!(einsum_symbol(55157), Some('\u{E001}'));
        let symbols = (52..60000).map(einsum_symbol).collect::<Option<Vec<_>>>().unwrap();
        assert!(symbols.windows(2).all(|pair| pair[0] < pair[1]));

        // The sequence ends with the last Unicode character.
        let last = char::MAX as usize - 140 - 0x800;
        assert_eq!(einsum_symbol(last), Some(char::MAX));
        assert_eq!(einsum_symbol(last + 1), None);
        assert_eq!(einsum_symbol(usize::MAX), None);
    }
}
