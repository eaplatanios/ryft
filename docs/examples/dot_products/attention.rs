// ANCHOR: imports
use ryft::{ArrayOperations, ProgramError};
// ANCHOR_END: imports

// ANCHOR: attention
/// Attention of `queries` with shape `[q, d]` over `keys` with shape `[k, d]`
/// and `values` with shape `[k, v]`, with the scores multiplied by the rank-0
/// `scale`. Returns the attention weights with shape `[q, k]` and the outputs
/// with shape `[q, v]`.
fn attention<A: ArrayOperations>(
    queries: &A,
    keys: &A,
    values: &A,
    scale: &A,
) -> Result<(A, A), ProgramError> {
    // Score every query against every key. The label `d` names the
    // dimension that both inputs share and the output lacks, so the einsum
    // sums over it.
    let scores = queries.einsum_with("qd,kd->qk", [keys])? * scale.clone();

    // Normalize the scores of each query over the keys, which is dimension 1.
    let weights = scores.softmax(1)?;

    // Average the values with the weights of each query.
    let outputs = weights.einsum_with("qk,kv->qv", [values])?;

    Ok((weights, outputs))
}
// ANCHOR_END: attention
