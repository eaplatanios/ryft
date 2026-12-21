//! Structured loops of the Mistral 5 mixers, i.e., the DeltaProduct recurrence over the sequence axis and the sparse
//! attention over blocks of queries.

use ryft_core::{
    ArrayMemberType, ArrayOperations, CapturePlacementContext, Domain, DomainTracer, MeshContext, NamedAxes,
    NestedTracer, NestedTracingContext, Parameterized, ProgramError, RematerializeOperation, Scan, ScanOptions, TopK,
    Typed, Value, rematerialize, scan,
};

use crate::attention::stack;
use crate::mistral::attention::{Mistral5SparseKeys, Mistral5SparseQueries};
use crate::mistral::delta_product::Mistral5DeltaProductSteps;

/// Number of queries whose keys [`Mistral5Loops::sparse_attention`] selects together, which is the query block size of
/// the shared attention.
#[cfg(not(test))]
const SELECTION_BLOCK_SIZE: usize = crate::attention::QUERY_BLOCK_SIZE;

/// Smaller query blocks let the reduced test configuration reach the blocked selection.
#[cfg(test)]
const SELECTION_BLOCK_SIZE: usize = 16;

/// [`scan`] loops of the Mistral 5 mixers. Keep the tracing requirements on the operations that build the loops. The
/// decoder calls the functions, and callers cannot construct their inputs.
pub trait Mistral5Loops: ArrayOperations {
    /// Applies every token of `steps` to the `F32` DeltaProduct `state` of shape `[batch, heads, value_size, key_size]`
    /// and returns the final state and the reads of shape `[sequence, batch, heads, value_size]`, which are multiplied
    /// by `scale`.
    fn delta_product(
        state: Self,
        steps: Mistral5DeltaProductSteps<Self>,
        scale: f64,
    ) -> Result<(Self, Self), ProgramError>;

    /// Attends from every query of `queries` to the `selected` keys of `keys` with the largest indexer scores among the
    /// keys that it can see, and returns the output of shape `[batch, queries, heads, head_size]`. The attention scores
    /// are multiplied by `scale`. Sequences longer than one query block are evaluated block by block.
    fn sparse_attention(
        queries: Mistral5SparseQueries<Self>,
        keys: Mistral5SparseKeys<Self>,
        selected: usize,
        scale: f64,
    ) -> Result<Self, ProgramError>;
}

impl<V: ArrayOperations + TopK> Mistral5Loops for V
where
    V::Type: ArrayMemberType + 'static,
    V::Domain: Scan
        + NamedAxes
        + MeshContext
        + CapturePlacementContext
        + Domain<Operation: From<RematerializeOperation<V::Type>>>,
    NestedTracer<V::Domain>: ArrayOperations + Typed<Type = V::Type> + Value<Domain = NestedTracingContext<V::Domain>>,
    DomainTracer<V::Domain>: ArrayOperations + TopK + Typed<Type = V::Type>,
{
    fn delta_product(state: V, steps: Mistral5DeltaProductSteps<V>, scale: f64) -> Result<(V, V), ProgramError> {
        scan(
            |_, state: NestedTracer<V::Domain>, steps: Mistral5DeltaProductSteps<NestedTracer<V::Domain>>| {
                steps.step(&state, scale)
            },
            state,
            steps,
            ScanOptions::new(),
        )
    }

    fn sparse_attention(
        queries: Mistral5SparseQueries<V>,
        keys: Mistral5SparseKeys<V>,
        selected: usize,
        scale: f64,
    ) -> Result<V, ProgramError> {
        let shape = queries.shape()?;
        let length = shape[1];
        if length <= SELECTION_BLOCK_SIZE {
            return queries.attend(&keys, selected, scale);
        }

        // Recomputing each block for differentiation keeps its scores and gathered keys out of the saved residuals.
        let inputs = queries.try_map_parameters(|array| stack(&array, SELECTION_BLOCK_SIZE))?;
        let block = rematerialize(
            |(queries, keys): (
                Mistral5SparseQueries<DomainTracer<V::Domain>>,
                Mistral5SparseKeys<DomainTracer<V::Domain>>,
            )| { queries.attend(&keys, selected, scale) },
        );
        let (_, output) = scan(
            |_,
             keys: Mistral5SparseKeys<NestedTracer<V::Domain>>,
             queries: Mistral5SparseQueries<NestedTracer<V::Domain>>| {
                let output = block.call((queries, keys.clone()))?;
                Ok((keys, output))
            },
            keys,
            inputs,
            ScanOptions::new(),
        )?;

        // Undo the leading block axis and drop the padding of the final block.
        let padded = [shape[0], length.next_multiple_of(SELECTION_BLOCK_SIZE), shape[2], shape[3]];
        let output = output.transpose([1, 0, 2, 3, 4])?.reshape(padded.as_slice())?;
        if padded[1] == length { Ok(output) } else { output.slice_axis(1, 0, length, 1) }
    }
}
