//! Read back each kernel result through one owned PJRT transfer. The enclosing submission joins this copy
//! with its producer, including on cancellation. A shard copy alone cannot report every producer failure.

use std::sync::Arc;

use ryft_core::{DataType, Execution, TypeError, bf16};
use ryft_kernels::KernelReadback;
use ryft_pjrt::{Event, Layout};
use ryft_xla::{Error, ExecutionError, Value};

/// One reusable destination for both rows of the attention result.
const BYTE_COUNT: usize = 2 * 32 * 128 * size_of::<bf16>();

pub(super) type Readback = KernelReadback<Vec<u8>>;

/// Queues a single device-to-host transfer without first waiting on the pending kernel outputs.
pub(super) fn readback(values: Vec<Value>, bytes: Vec<u8>) -> Execution<(Vec<Value>, Readback), Error> {
    readback_rows(values, bytes, 2)
}

/// Read a dense group of rows with one transfer after checking the full shape and byte count.
pub(super) fn readback_rows(
    values: Vec<Value>,
    bytes: Vec<u8>,
    rows: usize,
) -> Execution<(Vec<Value>, Readback), Error> {
    match copy(&values, bytes, rows, false) {
        Ok((event, _)) => transfer(event).and_then(|readback| Ok((values, readback))),
        Err(error) => Execution::ready(Err(error)),
    }
}

/// Optionally copy raw bytes for a verified dense result. Report the path actually taken.
pub(super) fn readback_with_layout(
    values: Vec<Value>,
    bytes: Vec<u8>,
    direct: bool,
) -> Execution<(Vec<Value>, Readback, bool), Error> {
    let (event, raw) = match copy(&values, bytes, 2, direct) {
        Ok(event) => event,
        Err(error) => return Execution::ready(Err(error)),
    };
    transfer(event).and_then(|readback| Ok((values, readback, raw)))
}

/// Copy a single live row. The caller keeps the dense assembly and inactive zeros on the host.
pub(super) fn readback_row(value: &Value, bytes: Vec<u8>) -> Execution<Readback, Error> {
    match copy(std::slice::from_ref(value), bytes, 1, false) {
        Ok((event, _)) => transfer(event),
        Err(error) => Execution::ready(Err(error)),
    }
}

/// A failed readiness query cannot establish completion. Retain the event for a subsequent wait.
pub(super) fn transfer<B: Send + 'static>(event: Event<B>) -> Execution<KernelReadback<B>, Error> {
    KernelReadback::pending(
        event,
        |event| matches!(event.ready(), Ok(true)),
        |event| event.r#await().map_err(|error| Arc::from(error.to_string())),
        |reason| Error::Execution(ExecutionError::AsynchronousFailure { reason }),
    )
}

/// A single local shard must cover the entire result. Request row-major bytes independently of its layout.
fn copy(values: &[Value], bytes: Vec<u8>, rows: usize, direct: bool) -> Result<(Event<Vec<u8>>, bool), Error> {
    let Some(Value::Array(attention)) = values.last() else {
        return Err(TypeError::invalid("expected an attention array as the last page result").into());
    };
    if attention.data_type() != DataType::BF16 || attention.shape().as_slice() != [rows, 32, 128] {
        return Err(TypeError::invalid(format!("expected a `bf16[{rows}, 32, 128]` attention result")).into());
    }
    let expected = rows * BYTE_COUNT / 2;
    if bytes.len() != expected {
        return Err(TypeError::invalid(format!("expected {expected} attention readback bytes")).into());
    }
    let [shard] = attention.shards() else {
        return Err(TypeError::invalid("expected one attention shard").into());
    };
    let buffer = shard.buffer().ok_or_else(|| TypeError::invalid("expected a local attention buffer"))?;
    if buffer.dimensions()? != [rows as u64, 32, 128] || !buffer.dynamic_dimensions()?.is_empty() {
        return Err(TypeError::invalid("expected one full static attention buffer").into());
    }
    let layout = Layout::dense_major_to_minor(3);
    // Raw transfers preserve physical order. Request the ordinary layout conversion unless all bytes
    // of the full static result are already in the required order with no extra storage.
    if direct
        && buffer.specification().is_ok_and(|specification| specification.layout == layout)
        && buffer.on_device_size_in_bytes().is_ok_and(|size| size == bytes.len())
    {
        return Ok((buffer.copy_raw_to_host_buffer(bytes, 0)?, true));
    }
    Ok((buffer.copy_to_host_buffer(Some(layout), bytes)?, false))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use pretty_assertions::assert_eq;
    use ryft_core::{ArrayType, DataType, TypeError};
    use ryft_xla::{Array, Error, ExecutionError, Session, Value};

    use crate::tests::test_for_each_platform;

    use super::{BYTE_COUNT, readback, readback_row, readback_rows, readback_with_layout, transfer};

    #[test]
    fn test_readback() {
        test_for_each_platform!(|_plugin, client, _platform| {
            let session = Session::builder().client(client).build().unwrap();
            let expected = (0..8192_u16).flat_map(u16::to_ne_bytes).collect::<Vec<_>>();
            let r#type = ArrayType::new_static(DataType::BF16, [2, 32, 128]);
            let attention = Array::from_host_buffer(&session, r#type, None, None, &expected).unwrap();
            let values = vec![Value::Array(attention)];
            assert_eq!(
                readback(values.clone(), vec![0; BYTE_COUNT + 1]).r#await().err(),
                Some(Error::from(TypeError::invalid("expected 16384 attention readback bytes"))),
            );
            for direct in [false, true] {
                let bytes = vec![0; BYTE_COUNT];
                let destination = bytes.as_ptr();
                let (values, result, raw) = readback_with_layout(values.clone(), bytes, direct).r#await().unwrap();
                assert!(!raw || direct);
                assert_eq!(values.len(), 1);
                let bytes = result.into_buffer().unwrap();
                assert_eq!(bytes.as_ptr(), destination);
                assert_eq!(bytes, expected);
            }
        });
    }

    #[test]
    fn test_readback_rows() {
        test_for_each_platform!(|_plugin, client, _platform| {
            let session = Session::builder().client(client).build().unwrap();
            let expected = (0..32768u16).flat_map(u16::to_ne_bytes).collect::<Vec<_>>();
            let r#type = ArrayType::new_static(DataType::BF16, [8, 32, 128]);
            let output = Array::from_host_buffer(&session, r#type, None, None, &expected).unwrap();
            let values = vec![Value::Array(output)];
            assert_eq!(
                readback_rows(values.clone(), vec![0; BYTE_COUNT], 2).r#await().err(),
                Some(Error::from(TypeError::invalid("expected a `bf16[2, 32, 128]` attention result"))),
            );
            assert_eq!(
                readback_rows(values.clone(), vec![0; BYTE_COUNT], 8).r#await().err(),
                Some(Error::from(TypeError::invalid("expected 65536 attention readback bytes"))),
            );
            let bytes = vec![0; 4 * BYTE_COUNT];
            let destination = bytes.as_ptr();
            let (_, result) = readback_rows(values, bytes, 8).r#await().unwrap();
            let bytes = result.into_buffer().unwrap();
            assert_eq!(bytes.as_ptr(), destination);
            assert_eq!(bytes, expected);
        });
    }

    #[test]
    fn test_readback_row() {
        test_for_each_platform!(|_plugin, client, _platform| {
            let session = Session::builder().client(client).build().unwrap();
            let expected = (0..4096u16).flat_map(u16::to_ne_bytes).collect::<Vec<_>>();
            let r#type = ArrayType::new_static(DataType::BF16, [1, 32, 128]);
            let row = Value::Array(Array::from_host_buffer(&session, r#type, None, None, &expected).unwrap());
            assert_eq!(
                readback_row(&row, vec![0; BYTE_COUNT]).r#await().err(),
                Some(Error::from(TypeError::invalid("expected 8192 attention readback bytes"))),
            );
            let bytes = vec![0; BYTE_COUNT / 2];
            let destination = bytes.as_ptr();
            let result = readback_row(&row, bytes).r#await().unwrap().into_buffer().unwrap();
            assert_eq!(result.as_ptr(), destination);
            assert_eq!(result, expected);
        });
    }

    #[test]
    fn test_transfer_failure() {
        let (event, promise) = ryft_pjrt::load_cpu_plugin().unwrap().event(vec![1]).unwrap();
        let completion = transfer(event);
        assert_eq!(completion.is_ready(), Ok(false));
        let error = ryft_pjrt::Error::aborted("failed attention readback");
        promise.set(Some(error.clone())).unwrap();
        let failure = Error::Execution(ExecutionError::AsynchronousFailure { reason: Arc::from(error.to_string()) });
        assert_eq!(completion.is_ready(), Err(failure.clone()));
        assert_eq!(completion.r#await().err(), Some(failure));
    }
}
