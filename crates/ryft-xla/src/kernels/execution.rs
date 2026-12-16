//! Repeated kernel execution with a fixed set of XLA arrays. A [binding](BoundKernel) keeps the executable and its
//! placed inputs together. Each submission gets its own execution context and completion fence.

use ryft_core::Execution;

use crate::execution::PreparedArguments;
use crate::{Array, CompiledProgram, Error, Session};

/// A fixed kernel and its resident input buffers, prepared by [`PreparedKernel::bind`](crate::PreparedKernel::bind) or
/// [`LoadedKernel::bind`](crate::LoadedKernel::bind). Binding checks the placement and groups buffers by device once.
/// Each submission reads the same inputs and produces independent output handles. Even when the compiler permits input
/// donation, the binding retains all inputs and any updates are returned as outputs.
///
/// Use separate bindings for different snapshots. The caller can have several independent submissions in flight and
/// collect each result through [`Execution::r#await`](<Execution::await>). Dropping the binding does not cancel
/// submitted work. When a step depends on the output of another step, pass the new inputs to
/// [`PreparedKernel::submit`](crate::PreparedKernel::submit) or
/// [`LoadedKernel::execute_async`](crate::LoadedKernel::execute_async)
/// instead of submitting the original snapshot again.
///
/// # Example
///
/// ```rust
/// # use ryft_kernels::KernelPipeline;
/// # use ryft_xla::{Array, Error, PreparedKernel};
/// #
/// # fn run(program: &PreparedKernel, snapshots: [Vec<Array>; 2]) -> Result<(), Error> {
/// let [first, second] = snapshots;
/// let calls = [program.bind(first)?, program.bind(second)?];
/// let mut pipeline = KernelPipeline::resident(2)?;
/// for (key, call) in calls.iter().enumerate() {
///     assert!(pipeline.try_submit_resident(key, || call.submit()));
/// }
///
/// while let Some((key, result)) = pipeline.complete() {
///     let outputs = result?;
///     // Use `key` to associate these outputs with their input snapshot.
/// #   let _ = (key, outputs);
/// }
/// # Ok(())
/// # }
/// ```
pub struct BoundKernel<'o> {
    /// The session to which these inputs were admitted.
    session: &'o Session,

    /// The fixed executable used for every submission.
    program: &'o CompiledProgram,

    /// Prepared inputs, without any per-invocation tokens, reservations or execution context.
    inputs: PreparedArguments,
}

impl<'o> BoundKernel<'o> {
    /// Places the complete input snapshot, including any captures, once for this kernel.
    pub(super) fn new(
        session: &'o Session,
        program: &'o CompiledProgram,
        logical_inputs: Vec<Array>,
    ) -> Result<Self, Error> {
        let inputs = session.prepare_bound_arguments(program, logical_inputs)?;
        Ok(Self { session, program, inputs })
    }

    /// Enqueues one call. Await its execution to observe producer, submission, reconstruction and device failures.
    /// Each call participates in session synchronization and receives its own execution context and completion fence.
    pub fn submit(&self) -> Execution<Vec<Array>, Error> {
        self.session.submit_bound_arguments(self.program, &self.inputs).and_then(|outputs| {
            self.program.validate_output_types(&outputs)?;
            Ok(outputs)
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;
    use std::time::Duration;

    use pretty_assertions::assert_eq;

    use ryft_core::Typed;
    use ryft_pjrt::{Error as PjrtError, ExecutionFence};

    use crate::execution::tests::{ExecutionFailureInjection, compile_doubling_function, inject_execution_failure};
    use crate::sessions::tests::{f32_scalar, read_first_shard};
    use crate::tests::execution_client;
    use crate::{CompilationOptions, ExecutionError};

    use super::*;

    #[test]
    fn test_bound_kernel_submit() {
        let client = execution_client();
        let session = Session::builder().client(client).build().unwrap();
        let mesh = session.device_mesh_for(&[], None).unwrap();
        let input = f32_scalar(&session, &mesh, 7.0);
        let options = CompilationOptions::new(mesh).with_donation_flags(true);
        let compiled = compile_doubling_function(&session, input.r#type().into_owned(), options);
        let bound = BoundKernel::new(&session, compiled.program(), vec![input]).unwrap();

        let first = bound.submit();
        let second = bound.submit();
        drop(bound);

        for execution in [second, first] {
            let outputs = execution.r#await().unwrap();
            assert_eq!(read_first_shard::<f32>(client, &outputs[0]), vec![14.0]);
        }
    }

    #[test]
    fn test_bound_kernel_submit_preserves_producer_failure() {
        let client = execution_client();
        let session = Session::builder().client(client).build().unwrap();
        let mesh = session.device_mesh_for(&[], None).unwrap();
        let input = f32_scalar(&session, &mesh, 3.0);
        let compiled = compile_doubling_function(&session, input.r#type().into_owned(), CompilationOptions::new(mesh));

        let (producer, promise) = client.event(()).unwrap();
        let input = input.with_execution_fence(ExecutionFence::new(vec![producer]));
        let (submitted, receiver) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let bound = BoundKernel::new(&session, compiled.program(), vec![input]).unwrap();
            let first = bound.submit();
            inject_execution_failure(ExecutionFailureInjection::BeforePublicReconstruction);
            let second = bound.submit();
            submitted.send((first.is_ready(), second.is_ready())).unwrap();

            let error = first.r#await().unwrap_err();
            assert!(matches!(&error, Error::Execution(ExecutionError::AsynchronousFailure { reason })
                if reason.contains("producer failed")));
            assert_eq!(second.r#await().unwrap_err(), error);
            assert_eq!(bound.submit().r#await().unwrap_err(), error);
        });

        let pending = receiver.recv_timeout(Duration::from_secs(60));
        promise.set(Some(PjrtError::aborted("producer failed"))).unwrap();
        worker.join().unwrap();
        assert_eq!(pending, Ok((Ok(false), Ok(false))));
    }
}
