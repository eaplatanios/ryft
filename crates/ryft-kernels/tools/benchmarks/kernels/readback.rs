//! Reads back the dense attention result through one owned PJRT transfer. The enclosing submission joins this copy with
//! its producer, including on cancellation. A shard copy alone cannot report every producer failure.

use std::sync::Arc;

use ryft::kernels::KernelReadback;
use ryft::pjrt::{Event, Layout};
use ryft::xla::{Error, ExecutionError, Value};
use ryft::{DataType, Execution, TypeError, bf16};

/// One reusable destination for both rows of the attention result.
pub(super) const BYTE_COUNT: usize = 2 * 32 * 128 * size_of::<bf16>();

/// The submission retains the host storage until the transfer completes.
pub(super) type Readback = KernelReadback<Vec<u8>>;

/// Queues the copy without waiting on the pending kernel outputs. A failed readiness query cannot establish completion,
/// so the event remains available for a subsequent wait.
pub(super) fn readback(values: Vec<Value>, bytes: Vec<u8>) -> Execution<(Vec<Value>, Readback), Error> {
    let event = match copy(&values, bytes) {
        Ok(event) => event,
        Err(error) => return Execution::ready(Err(error)),
    };
    KernelReadback::pending(
        event,
        |event| matches!(event.ready(), Ok(true)),
        |event| event.r#await().map_err(|error| Arc::from(error.to_string())),
        |reason| Error::Execution(ExecutionError::AsynchronousFailure { reason }),
    )
    .and_then(|readback| Ok((values, readback)))
}

/// A single local shard must cover the entire result. Request row-major bytes independently of its layout.
fn copy(values: &[Value], bytes: Vec<u8>) -> Result<Event<Vec<u8>>, Error> {
    let Some(Value::Array(attention)) = values.last() else {
        return Err(TypeError::invalid("expected an attention array as the last page result").into());
    };
    if attention.data_type() != DataType::BF16 || attention.shape().as_slice() != [2, 32, 128] {
        return Err(TypeError::invalid("expected a `bf16[2, 32, 128]` attention result").into());
    }
    if bytes.len() != BYTE_COUNT {
        return Err(TypeError::invalid(format!("expected {BYTE_COUNT} attention readback bytes")).into());
    }

    let [shard] = attention.shards() else {
        return Err(TypeError::invalid("expected one attention shard").into());
    };
    let buffer = shard.buffer().ok_or_else(|| TypeError::invalid("expected a local attention buffer"))?;
    if buffer.dimensions()? != [2, 32, 128] || !buffer.dynamic_dimensions()?.is_empty() {
        return Err(TypeError::invalid("expected one full static attention buffer").into());
    }

    Ok(buffer.copy_to_host_buffer(Some(Layout::dense_major_to_minor(3)), bytes)?)
}
