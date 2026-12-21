//! CUDA resources and stream ordering for two ranks in one process.
//!
//! `DevicePair` submits both ranks in one NCCL group. Each rank records an event after the gather so that its
//! compute stream can start the local product early and wait for the remote shard before reading it.

use std::ptr;
use std::sync::OnceLock;

use ryft_core::bf16;

use crate::collectives::ffi::{Cublas, CublasContext, Nccl, NcclComm};
use crate::collectives::{Completion, CudaCollectiveSchedule, Ranks};
use crate::drivers::{CudaDriver, CudaDriverApi};
use crate::ffi::{CUctx_st, CUevent_st, CUstream_st, CollectiveApi, EVENT_DISABLE_TIMING, NOT_READY};
use crate::{CudaVersion, Error};

/// One communicator, input pair and result pair per device in the same fixed rank order.
pub(super) struct DevicePair {
    /// CUDA, NCCL and cuBLAS functions shared by both ranks.
    api: &'static Api,

    /// Number of elements per row of each square input shard.
    width: usize,

    /// Device resources in the order in which the caller supplied the device ordinals.
    ranks: [Rank; 2],

    /// NCCL communicators in rank order. Both must close before either rank releases its buffers.
    communicators: [*mut NcclComm; 2],
}

impl DevicePair {
    /// Checks both device capabilities before retaining either primary context. Initializes communication only after
    /// both ranks have storage, streams and events.
    pub(super) fn new(devices: [i32; 2], width: usize) -> Result<Self, Error> {
        let api = Api::load()?;
        let mut pair = Self {
            api,
            width,
            ranks: devices.map(|device| Rank { device, ..Rank::default() }),
            communicators: [ptr::null_mut(); 2],
        };

        api.driver.with_saved_context(|| {
            for [device, peer] in [devices, [devices[1], devices[0]]] {
                if api.driver.device_compute_capability(device)?.major() < 8 {
                    return Err(Error::unavailable("CUDA BF16 collectives require compute capability 8.0 or newer"));
                }

                let mut accessible = 0;

                // SAFETY: The driver checks both ordinals. The output slot remains valid through the call.
                api.check(
                    unsafe { api.cuda.can_access_peer()(&mut accessible, device, peer) },
                    "cuDeviceCanAccessPeer",
                )?;

                if accessible == 0 {
                    return Err(Error::unavailable("CUDA collectives require bidirectional peer access"));
                }
            }

            for rank in &mut pair.ranks {
                if let Err(error) = rank.initialize(api, width * width) {
                    let mut errors = vec![error];
                    for rank in &pair.ranks {
                        rank.release(api, &mut errors);
                    }

                    return Err(Error::combine(errors).unwrap());
                }
            }

            // Failed initialization leaves the communicators in an indeterminate state. Do not destroy a partial group
            // or release the contexts it may still use.

            // SAFETY: Both device ordinals are valid and the two writable communicator slots are in rank order.
            check(
                unsafe { api.nccl.initialize()(pair.communicators.as_mut_ptr(), 2, devices.as_ptr()) },
                "ncclCommInitAll",
            )
        })?;

        Ok(pair)
    }

    /// Submits both ranks in one NCCL group on the calling thread. Every successfully opened group must close, even if
    /// an enqueue fails. Both streams can record their receive events only after the group closes successfully.
    fn gather(&self) -> Result<(), Error> {
        const NCCL_BFLOAT16: i32 = 9;

        let api = self.api;

        // SAFETY: The NCCL group is confined to this call. Each send buffer contains exactly one shard and each receive
        // buffer has space for two. Both ranks share the same element count and communicator order.
        unsafe {
            check(api.nccl.start()(), "ncclGroupStart")?;

            // Each communicator selects its own device. Bind its context explicitly as well because older NCCL releases
            // query stream capture on the calling thread.
            let mut contexts = [0; 2];
            let mut statuses = [0; 2];
            for (index, rank) in self.ranks.iter().enumerate() {
                contexts[index] = api.driver.api().context_set_current()(rank.context);
                statuses[index] = api.nccl.gather()(
                    rank.left as *const _,
                    rank.gathered as *mut _,
                    self.width * self.width,
                    NCCL_BFLOAT16,
                    self.communicators[index],
                    rank.communication,
                );
            }

            // Finish both calls and close the group before checking any status. Returning early, even after a failed
            // context switch, could leave the other rank waiting for its peer.
            let end = api.nccl.end()();
            let failures = [
                api.check(contexts[0], "cuCtxSetCurrent"),
                check(statuses[0], "ncclAllGather (rank 0)"),
                api.check(contexts[1], "cuCtxSetCurrent"),
                check(statuses[1], "ncclAllGather (rank 1)"),
                check(end, "ncclGroupEnd"),
            ];

            Error::combine(failures.into_iter().filter_map(Result::err).collect()).map_or(Ok(()), Err)
        }
    }
}

impl Completion for DevicePair {
    fn is_ready(&self) -> Result<bool, Error> {
        let api = self.api;
        let mut ready = true;

        for (rank, comm) in self.ranks.iter().zip(self.communicators) {
            // SAFETY: CUDA permits event queries from another current context. The completion event depends on the
            // receive event, and the rank retains both the event and its communicator through this poll.
            unsafe {
                match api.driver.api().event_query()(rank.completed) {
                    NOT_READY => ready = false,
                    status => api.check(status, "cuEventQuery")?,
                }

                // Check both communicators even when one of the ranks is still waiting for its peer.
                let mut status = 0;
                check((api.nccl.status())(comm, &mut status), "ncclCommGetAsyncError")?;
                check(status, "asynchronous NCCL operation")?;
            }
        }

        Ok(ready)
    }
}

impl Ranks for DevicePair {
    fn upload(&mut self, left: [&[bf16]; 2], right: [&[bf16]; 2]) -> Result<(), Error> {
        let api = self.api;
        api.driver.with_saved_context(|| {
            for (index, rank) in self.ranks.iter().enumerate() {
                api.select(rank)?;

                // SAFETY: Each host slice matches its destination allocation and remains live through the synchronous
                // copy. The default stream must finish any staged transfers before the non-blocking streams read them.
                unsafe {
                    for (destination, source) in [(rank.left, left[index]), (rank.right, right[index])] {
                        api.check(
                            (api.cuda.upload())(destination, source.as_ptr().cast(), size_of_val(source)),
                            "cuMemcpyHtoD",
                        )?;
                    }

                    api.check((api.cuda.stream_synchronize())(ptr::null_mut()), "cuStreamSynchronize")?;
                }
            }

            Ok(())
        })
    }

    fn submit(&mut self, schedule: CudaCollectiveSchedule) -> Result<(), Error> {
        self.api.driver.with_saved_context(|| {
            self.gather()?;
            for (index, rank) in self.ranks.iter().enumerate() {
                rank.compute(self.api, self.width, index, schedule)?;
            }
            Ok(())
        })
    }

    fn download(&mut self, rank: usize) -> Result<(Vec<bf16>, Vec<f32>), Error> {
        let api = self.api;
        let rank = &self.ranks[rank];

        api.driver.with_saved_context(|| {
            api.select(rank)?;
            let count = 2 * self.width * self.width;
            let mut gathered = vec![bf16::ZERO; count];
            let mut product = vec![0f32; count];

            // SAFETY: The completion event covers all writes. The synchronous copies fill the initialized vectors from
            // matching `BF16` and `F32` buffers of exactly the same sizes.
            unsafe {
                api.check(
                    (api.cuda.download())(gathered.as_mut_ptr().cast(), rank.gathered, 2 * count),
                    "cuMemcpyDtoH",
                )?;
                api.check((api.cuda.download())(product.as_mut_ptr().cast(), rank.product, 4 * count), "cuMemcpyDtoH")?;
            }

            Ok((gathered, product))
        })
    }

    fn release(&mut self) -> Result<(), Error> {
        let api = self.api;
        api.driver.with_saved_context(|| {
            let mut errors = Vec::new();
            for comm in self.communicators {
                // SAFETY: Both ranks are drained. Destroy each member of this local group before releasing storage.
                if let Err(error) = check(unsafe { (api.nccl.destroy())(comm) }, "ncclCommDestroy") {
                    errors.push(error);
                }
            }

            // A communicator that failed to shut down may still access the other rank's storage.
            if errors.is_empty() {
                for rank in &self.ranks {
                    rank.release(api, &mut errors);
                }
            }

            Error::combine(errors).map_or(Ok(()), Err)
        })
    }
}

/// Holds the driver and vendor libraries for the lifetime of the process. A quarantined communicator may still execute
/// vendor code after the last session goes away. A failed lookup leaves the cache empty.
struct Api {
    /// Keeps the driver library loaded and restores the caller's context after operations on either rank.
    driver: CudaDriver,

    /// Additional driver functions for primary contexts, peer access queries, streams and device storage.
    cuda: CollectiveApi,

    /// NCCL functions for communicator management, grouped all-gathers and asynchronous error queries.
    nccl: Nccl,

    /// cuBLAS functions for binding each handle to its compute stream and issuing matrix products.
    blas: Cublas,
}

impl Api {
    /// Resolves all three libraries and checks the NCCL ABI before acquiring any device resources.
    fn load() -> Result<&'static Self, Error> {
        static API: OnceLock<Api> = OnceLock::new();

        if let Some(api) = API.get() {
            return Ok(api);
        }
        if !cfg!(all(target_os = "linux", target_pointer_width = "64")) {
            return Err(Error::unavailable("CUDA collectives require 64-bit Linux"));
        }

        let driver = CudaDriver::load(CudaVersion::CUDA_13_0)?;
        let cuda = driver.api().collective_api()?;
        let nccl = Nccl::load()?;

        // NCCL 2.10.3 added `BF16` support. Older releases use a shorter version encoding.
        let mut version = 0;

        // SAFETY: The version query initializes a single signed integer.
        check(unsafe { (nccl.version())(&mut version) }, "ncclGetVersion")?;
        if version < 21_003 {
            return Err(Error::unavailable("CUDA BF16 collectives require NCCL 2.10.3 or newer"));
        }

        let blas = Cublas::load()?;
        Ok(API.get_or_init(|| Self { driver, cuda, nccl, blas }))
    }

    /// Resolves CUDA errors using the same library that issued the operation.
    fn check(&self, status: i32, operation: &str) -> Result<(), Error> {
        self.driver.api().validate_status(status, operation)
    }

    /// Activates a retained context inside a scope that restores the caller's binding.
    fn select(&self, rank: &Rank) -> Result<(), Error> {
        // SAFETY: Each initialized rank owns a reference to its primary context.
        self.check(unsafe { (self.driver.api().context_set_current())(rank.context) }, "cuCtxSetCurrent")
    }
}

/// Owns one device's context, streams, events, cuBLAS handle and buffers. Null slots allow cleanup after partial
/// initialization. Once work starts, release requires confirmed completion on both ranks. Dropping the slots alone
/// cannot free storage still in use by a peer.
#[derive(Default)]
struct Rank {
    /// CUDA device ordinal used to retain and release the primary context.
    device: i32,

    /// Primary context that owns this rank's streams, events and allocations.
    context: *mut CUctx_st,

    /// Stream on which NCCL gathers the two input shards.
    communication: *mut CUstream_st,

    /// Stream on which cuBLAS computes both halves of the product.
    compute: *mut CUstream_st,

    /// Event recorded after the all-gather. The compute stream waits for it before reading the remote shard.
    received: *mut CUevent_st,

    /// Event recorded after both products and the wait for the all-gather on this rank.
    completed: *mut CUevent_st,

    /// cuBLAS handle bound to this rank's compute stream.
    blas: *mut CublasContext,

    /// Device address of the local `BF16` left-hand side input shared by the all-gather and the local product.
    left: u64,

    /// Device address of the local `BF16` right-hand side input used for both products.
    right: u64,

    /// Device address of both `BF16` left-hand side input shards stacked in rank order.
    gathered: u64,

    /// Device address of the `F32` product. Each half contains the rows for the corresponding source rank.
    product: u64,
}

impl Rank {
    /// Allocates the buffers and binds the streams for one rank before NCCL establishes peer access.
    fn initialize(&mut self, api: &Api, count: usize) -> Result<(), Error> {
        const NON_BLOCKING: u32 = 1;

        // SAFETY: All output slots are distinct and initially empty. The retained primary context owns all subsequent
        // allocations. The checked width bounds the largest allocation to 512 MiB.
        unsafe {
            api.check(api.cuda.retain()(&mut self.context, self.device), "cuDevicePrimaryCtxRetain")?;
            api.select(self)?;

            for stream in [&mut self.communication, &mut self.compute] {
                api.check(api.cuda.stream_create()(stream, NON_BLOCKING), "cuStreamCreate")?;
            }
            for event in [&mut self.received, &mut self.completed] {
                api.check(api.driver.api().event_create()(event, EVENT_DISABLE_TIMING), "cuEventCreate")?;
            }

            check(api.blas.create()(&mut self.blas), "cublasCreate")?;
            check(api.blas.set_stream()(self.blas, self.compute), "cublasSetStream")?;

            for (slot, bytes) in [
                (&mut self.left, 2 * count),
                (&mut self.right, 2 * count),
                (&mut self.gathered, 4 * count),
                (&mut self.product, 8 * count),
            ] {
                api.check((api.cuda.allocate())(slot, bytes), "cuMemAlloc")?;
            }
        }
        Ok(())
    }

    /// Queues `Bᵀ Aᵀ` in cuBLAS column-major order. The same bytes represent `A B` in row-major order, so the product
    /// goes directly into the output rows for `tile`.
    fn multiply(&self, api: &Api, width: usize, left: u64, tile: usize) -> Result<(), Error> {
        const CUDA_R_16BF: i32 = 14;
        const CUDA_R_32F: i32 = 0;
        const CUBLAS_COMPUTE_32F: i32 = 68;
        const CUBLAS_GEMM_DEFAULT: i32 = -1;

        let output = self.product + (4 * tile * width * width) as u64;
        let n = width as i32;
        let (alpha, beta) = (1f32, 0f32);

        // SAFETY: The handle uses host scalars. Each operand spans a square `BF16` shard and the two tiles write
        // disjoint halves of the `F32` output. These buffers cannot be replaced while either product is in flight.
        let status = unsafe {
            api.blas.multiply()(
                self.blas,
                0,
                0,
                n,
                n,
                n,
                ptr::from_ref(&alpha).cast(),
                self.right as *const _,
                CUDA_R_16BF,
                n,
                left as *const _,
                CUDA_R_16BF,
                n,
                ptr::from_ref(&beta).cast(),
                output as *mut _,
                CUDA_R_32F,
                n,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT,
            )
        };

        check(status, "cublasGemmEx")
    }

    /// Orders the two products around the receive event. Only the immutable local shard can be read before the gather
    /// completes. The remote product always waits for the receive event.
    fn compute(&self, api: &Api, width: usize, local: usize, schedule: CudaCollectiveSchedule) -> Result<(), Error> {
        api.select(self)?;

        // SAFETY: Both streams and events belong to this rank. The previous submission completed before this one could
        // reuse the events or overwrite either output tile.
        unsafe {
            api.check(api.driver.api().event_record()(self.received, self.communication), "cuEventRecord")?;
            if schedule == CudaCollectiveSchedule::Overlapped {
                self.multiply(api, width, self.left, local)?;
            }

            api.check(api.cuda.stream_wait()(self.compute, self.received, 0), "cuStreamWaitEvent")?;
            if schedule == CudaCollectiveSchedule::Serial {
                self.multiply(api, width, self.left, local)?;
            }

            let remote = 1 - local;
            let left = self.gathered + (2 * remote * width * width) as u64;
            self.multiply(api, width, left, remote)?;

            api.check(api.driver.api().event_record()(self.completed, self.compute), "cuEventRecord")
        }
    }

    /// Attempts every independent cleanup, including resources created before a setup error.
    fn release(&self, api: &Api, errors: &mut Vec<Error>) {
        if self.context.is_null() {
            return;
        }

        if let Err(error) = api.select(self) {
            errors.push(error);
            return;
        }

        let mut record = |result: Result<(), Error>| {
            if let Err(error) = result {
                errors.push(error);
            }
        };

        // SAFETY: Each non-empty slot is owned by this rank. There is no pending GPU work or live peer access.
        unsafe {
            if !self.blas.is_null() {
                record(check(api.blas.destroy()(self.blas), "cublasDestroy"));
            }

            for address in [self.product, self.gathered, self.right, self.left] {
                if address != 0 {
                    record(api.check(api.cuda.free()(address), "cuMemFree"));
                }
            }

            for event in [self.completed, self.received] {
                if !event.is_null() {
                    record(api.check(api.driver.api().event_destroy()(event), "cuEventDestroy"));
                }
            }

            for stream in [self.compute, self.communication] {
                if !stream.is_null() {
                    record(api.check(api.cuda.stream_destroy()(stream), "cuStreamDestroy"));
                }
            }

            record(api.check(api.cuda.release()(self.device), "cuDevicePrimaryCtxRelease"));
        }
    }
}

/// Converts a non-zero status from NCCL or cuBLAS into an error that identifies the failing operation.
fn check(status: i32, operation: &str) -> Result<(), Error> {
    if status == 0 { Ok(()) } else { Err(Error::internal(format!("{operation} failed with status {status}"))) }
}
