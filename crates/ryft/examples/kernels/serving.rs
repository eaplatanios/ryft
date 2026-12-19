//! Serves attention requests with the batch binder that the `ryft-kernels` README describes. Each request packs its
//! four inputs into one byte packet. The example submits requests through a catalog selection with a chained readback,
//! through a pipeline on the calling thread and on two host workers, and through a page pool, first as a group of two
//! requests and then as a single request. All requests read one shared prefix page and replace their own tail pages.
//!
//! Host functions stand in for the upload, launch and readback of a device backend, so the whole program runs in the
//! interpreter. Every key is zero, so each query gives its live tokens equal weights and returns their mean value.
//!
//! ```sh
//! cargo run -p ryft --no-default-features --example kernels_serving
//! ```

use std::error::Error;
use std::sync::Arc;
use std::time::Duration;

use ryft::kernels::{
    KernelCatalog, KernelContract, KernelDefinition, KernelEnvironment, KernelInputBuffers, KernelNumerics,
    KernelPageAccess, KernelPagePool, KernelPageUpdate, KernelPending, KernelPipeline, KernelRequest, KernelVariant,
};
use ryft::{Array, ArrayType, Concatenate, DataType, Dot, DotDimensionNumbers, Execution, ProgramError, Typed, kernel};

/// Computes `softmax(queries keyᵀ) value` for each query row, over the first `lengths[row]` tokens.
#[kernel(
    batch(key, value, queries, lengths),
    requires = value.shape()[0] == key.shape()[0] && queries.shape()[1] == key.shape()[1]
        && lengths.shape()[0] == queries.shape()[0],
)]
fn attend(
    #[input(data_type = F32, rank = 2)] key: &Array,
    #[input(data_type = F32, rank = 2)] value: &Array,
    #[input(data_type = F32, rank = 2)] queries: &Array,
    #[input(data_type = U32, rank = 1)] lengths: &Array,
    #[output(data_type = F32, shape = [queries.shape()[0], value.shape()[1]])] output: &mut Array,
) {
    let tokens = iota_nd::<u32>([queries.shape()[0], key.shape()[0]], 1);
    let live = tokens < lengths.load().broadcast([queries.shape()[0], key.shape()[0]], [0]);
    let logits = queries.load().dot::<f32>(key.load().transpose([1, 0]));
    let scores = select(live, logits, -3.4028235e38);
    let maximum = scores.max([1]).broadcast([queries.shape()[0], key.shape()[0]], [0]);
    let weights = (scores - maximum).exp();
    let total = weights.sum([1]).broadcast([queries.shape()[0], key.shape()[0]], [0]);
    output.store((weights / total).dot::<f32>(value.load()));
}

/// One request of the application. It brings two new tokens, reads the shared prefix page and replaces its own tail
/// page, whose number is the request ID.
#[derive(Clone)]
struct Request {
    id: u64,
    key: Array,
    value: Array,
    queries: Array,
    lengths: Array,
    pages: [KernelPageAccess; 2],
}

impl Request {
    /// Creates a request whose two new tokens have the values `[v, 10 v]` for each `v` in `values`.
    fn new(id: u64, values: [f32; 2], lengths: [u32; 2]) -> Result<Self, ProgramError> {
        Ok(Self {
            id,
            key: Array::matrix(2, 2, vec![0.0f32; 4])?,
            value: Array::matrix(2, 2, vec![values[0], 10.0 * values[0], values[1], 10.0 * values[1]])?,
            queries: Array::matrix(2, 2, vec![1.0f32, 0.0, 0.0, 1.0])?,
            lengths: Array::vector(lengths.to_vec())?,
            pages: [
                KernelPageAccess::Read { page: 0, generation: 0 },
                KernelPageAccess::Replace { page: id as usize, generation: 0 },
            ],
        })
    }
}

/// Stands in for a host-to-device transfer of a packet.
fn upload(bytes: Arc<[u8]>) -> Result<Array, ProgramError> {
    Array::vector(bytes.to_vec())
}

/// Stands in for a device launch of the selected kernel. The interpreter finishes before this function returns.
fn interpret(definition: &KernelDefinition, inputs: Vec<Array>) -> Execution<Vec<Array>, ProgramError> {
    Execution::ready(definition.interpret(inputs, 1))
}

/// Stands in for a device-to-host copy of the first output into `destination`.
fn enqueue_readback(outputs: Vec<Array>, mut destination: Vec<f32>) -> Execution<Vec<f32>, ProgramError> {
    Execution::ready(outputs[0].elements::<f32>().map(|elements| {
        destination.copy_from_slice(&elements);
        destination
    }))
}

/// Converts a catalog error into the error type of the submissions.
fn invalid(error: impl Error) -> ProgramError {
    ProgramError::InvalidArgument { message: error.to_string() }
}

/// Returns a `[2, 2]` matrix with the given elements in row-major order.
fn matrix(elements: [f32; 4]) -> Result<Array, ProgramError> {
    Array::matrix(2, 2, elements.to_vec())
}

fn main() -> Result<(), Box<dyn Error>> {
    let requests = vec![
        Request::new(1, [1.0, 2.0], [1, 2])?,
        Request::new(2, [3.0, 4.0], [2, 2])?,
        Request::new(3, [5.0, 6.0], [2, 1])?,
    ];
    let expected = [matrix([1.0, 10.0, 1.5, 15.0])?, matrix([3.5, 35.0, 3.5, 35.0])?, matrix([5.5, 55.0, 5.0, 50.0])?];
    let Request { key, value, queries, lengths, .. } = requests[0].clone();

    // Specialize the kernel for the input types and pack the four inputs of the first request into one byte array.
    let (definition, binder) =
        attend::specialize(&key.r#type(), &value.r#type(), &queries.r#type(), &lengths.r#type())?;
    let packet = binder.pack(&key, &value, &queries, &lengths)?;

    // Packing into an existing allocation or into a pool of shared buffers produces the same bytes.
    let mut bytes = vec![0u8; Array::element_count(binder.batch().packed_type())?];
    binder.pack_into(&mut bytes, &key, &value, &queries, &lengths)?;
    assert_eq!(bytes.as_slice(), packet.storage_bytes());

    let mut buffers = KernelInputBuffers::new(binder.batch(), 2)?;
    let packet = binder.try_pack(&mut buffers, &key, &value, &queries, &lengths)?;
    assert_eq!(packet.as_deref(), Some(bytes.as_slice()));

    // Publish the interpreted kernel as the only variant of its contract. `enqueue` uploads a packet, unpacks it in
    // the declared order, binds the inputs in executable order and launches the selected program.
    let contract = binder.contract("attend", 1, KernelEnvironment::Interpreter, KernelNumerics::Exact)?;
    let mut catalog = KernelCatalog::new(1);
    let variant = KernelVariant::new("interpreter", 1..=1, Duration::ZERO, Duration::ZERO, Duration::ZERO)?;
    catalog.publish(&contract, variant, definition)?;
    let enqueue = |_id: u64, packet: Arc<[u8]>| {
        let (key, value, queries, lengths) = binder.unpack(&upload(packet)?)?;
        let ((key, value, queries, lengths), _) = binder.bind(&key, &value, &queries, &lengths)?;
        let selection = catalog.select(&contract, KernelRequest::new(1, 1)).map_err(invalid)?;
        selection.submit(vec![key, value, queries, lengths], interpret).map_err(invalid)
    };

    // Chain a readback to one submission and poll for up to one millisecond before blocking.
    let submission = enqueue(1, Arc::from(bytes.as_slice()))?;
    let destination = vec![0.0f32; 4];
    let pending = submission.then(|outputs| enqueue_readback(outputs, destination));
    let result = pending.await_with_polling(Duration::from_millis(1))?;
    assert_eq!(result, expected[0].elements::<f32>()?);

    // Submit all requests through a pipeline on this thread.
    let arrived = requests.clone().into_iter();
    let mut pipeline = KernelPipeline::new(binder.batch(), 4)?;
    let mut deferred = Vec::new();

    for request in arrived {
        let accepted = binder.try_submit(
            &mut pipeline,
            request.id,
            &request.key,
            &request.value,
            &request.queries,
            &request.lengths,
            |packet| enqueue(request.id, packet),
        )?;
        if !accepted {
            deferred.push(request);
        }
    }

    let mut completed = Vec::new();
    while let Some((id, result)) = pipeline.complete() {
        completed.push((id, result?));
    }
    assert!(deferred.is_empty());
    assert_eq!(completed.len(), 3);
    for (id, outputs) in completed {
        assert_eq!(outputs, [expected[id as usize - 1].clone()]);
    }

    // Submit the same requests again from two host workers.
    let arrived = requests.into_iter();
    let mut deferred = Vec::new();
    let completed = std::thread::scope(|scope| -> Result<_, ryft::ProgramError> {
        let mut pipeline = KernelPipeline::new(binder.batch(), 4)?;
        let workers = pipeline.dispatcher(scope, 2)?;

        for request in arrived {
            let id = request.id;
            let accepted = binder.try_dispatch(
                &mut pipeline,
                &workers,
                id,
                &request.key,
                &request.value,
                &request.queries,
                &request.lengths,
                move |packet| enqueue(id, packet),
            )?;
            if !accepted {
                deferred.push(request);
            }
        }

        let mut completed = Vec::new();
        while let Some((id, result)) = pipeline.complete() {
            completed.push((id, result?));
        }

        Ok(completed)
    })?;
    assert!(deferred.is_empty());
    assert_eq!(completed.len(), 3);
    for (id, outputs) in completed {
        assert_eq!(outputs, [expected[id as usize - 1].clone()]);
    }

    // The page pool holds the keys and values of a shared prefix (page 0) and of three private tails. The prefix
    // tokens have the values 1 and 2.
    let zeros = matrix([0.0; 4])?;
    let tail = [zeros.clone(), zeros.clone()];
    let pool = KernelPagePool::new(vec![[zeros, matrix([1.0, 10.0, 2.0, 20.0])?], tail.clone(), tail.clone(), tail])?;

    // A grouped program serves two requests with one packet and one set of shared weights.
    let group = binder.group::<2>(256)?;
    let mut buffers = KernelInputBuffers::new(group.batch(), 1)?;

    // The host program attends over the prefix and the two new tokens of each request, then projects the result with
    // the weights. Its new tail holds the new tokens. Both contracts list the page arrays first, then the packet and
    // the weights.
    let launch = |_: &(), inputs: Vec<Array>| {
        let serve = || -> Result<Vec<(Array, [Array; 2])>, ProgramError> {
            let (pages, shared) = inputs.split_at(inputs.len() - 2);
            let requests = match pages.len() {
                8 => binder.unpack_group(&group, &shared[0])?.to_vec(),
                _ => vec![binder.unpack(&shared[0])?],
            };
            let mut results = Vec::new();
            for (page, (key, value, queries, lengths)) in pages.chunks(4).zip(requests) {
                let keys = Array::concatenate([&page[0], &key], 0)?;
                let values = Array::concatenate([&page[1], &value], 0)?;
                let attention = attend(&keys, &values, &queries, &lengths)?;
                results.push((attention.dot(&shared[1], &DotDimensionNumbers::matmul())?, [key, value]));
            }
            Ok(results)
        };
        Execution::ready(serve())
    };
    let page = ArrayType::new_static(DataType::F32, [2, 2]);
    let shared = |packet: &ArrayType| vec![packet.clone(), page.clone()];
    let grouped_inputs = [vec![page.clone(); 8], shared(group.batch().packed_type())].concat();
    let single_inputs = [vec![page.clone(); 4], shared(binder.batch().packed_type())].concat();
    let grouped = KernelContract::new(
        "pages",
        1,
        KernelEnvironment::Interpreter,
        KernelNumerics::Exact,
        grouped_inputs,
        vec![],
        vec![],
    )?;
    let single = KernelContract::new(
        "page",
        1,
        KernelEnvironment::Interpreter,
        KernelNumerics::Exact,
        single_inputs,
        vec![],
        vec![],
    )?;
    let mut paged = KernelCatalog::new(1);
    paged.publish(&grouped, KernelVariant::new("host", 2..=2, Duration::ZERO, Duration::ZERO, Duration::ZERO)?, ())?;
    paged.publish(&single, KernelVariant::new("host", 1..=1, Duration::ZERO, Duration::ZERO, Duration::ZERO)?, ())?;

    // `publish` commits a request's new tail page and records its output.
    let mut published = Vec::new();
    let mut publish = |id: u64, update: KernelPageUpdate<'_, Array, 2>, (output, tail): (Array, [Array; 2])| {
        update.commit(vec![tail])?;
        published.push((id, output));
        Ok::<_, Box<dyn Error>>(())
    };

    // The weights swap the two output channels.
    let a = Request::new(1, [3.0, 4.0], [2, 4])?;
    let b = Request::new(2, [5.0, 6.0], [4, 1])?;
    let weights = matrix([0.0, 1.0, 1.0, 0.0])?;
    let selection = paged.select(&grouped, KernelRequest::new(1, 2))?;
    let first = binder.prepare_inputs(&a.key, &a.value, &a.queries, &a.lengths)?;
    let second = binder.prepare_inputs(&b.key, &b.value, &b.queries, &b.lengths)?;
    if let Some(bytes) = group.try_pack(&mut buffers, &[first, second])? {
        let packet = upload(bytes)?;
        let call = pool.submit_group(selection, [&a.pages, &b.pages], [packet, weights], launch)?;
        let (results, [update_a, update_b]) = call.await_group()?;
        // Each request can accept or reject its own replacements.
        publish(a.id, update_a, results[0].clone())?;
        publish(b.id, update_b, results[1].clone())?;
    }

    // A single request reads the same prefix while it replaces the third tail.
    let c = Request::new(3, [7.0, 8.0], [4, 2])?;
    let selection = paged.select(&single, KernelRequest::new(1, 1))?;
    let accesses = c.pages.clone();
    let packet = binder.pack(&c.key, &c.value, &c.queries, &c.lengths)?;
    let weights = matrix([0.0, 1.0, 1.0, 0.0])?;
    let submission = pool.submit(selection, &accesses, [packet, weights], launch)?;
    let (mut results, update) = submission.r#await()?;
    publish(c.id, update, results.remove(0))?;

    // Request `a` attends to the values 1, 2, 3 and 4. Its rows take the means of the first two and of all four,
    // `[1.5, 15]` and `[2.5, 25]`, and the weights swap their channels.
    assert_eq!(
        published,
        [
            (1, matrix([15.0, 1.5, 25.0, 2.5])?),
            (2, matrix([35.0, 3.5, 10.0, 1.0])?),
            (3, matrix([45.0, 4.5, 15.0, 1.5])?),
        ]
    );
    for request in [&a, &b, &c] {
        let (generation, tail) = pool.page(request.id as usize)?;
        assert_eq!(generation, 1);
        assert_eq!(tail.as_ref(), &[request.key.clone(), request.value.clone()]);
    }

    Ok(())
}
