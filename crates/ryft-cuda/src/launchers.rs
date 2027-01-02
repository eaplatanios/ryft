//! CUDA kernel submission and module ownership in externally managed contexts.
//!
//! A [`CudaKernelLauncher`] keeps a bounded cache per context and device. A hit borrows its module through submission
//! and the recording of completion evidence on the launch stream. A miss may unload modules whose submissions are known
//! complete. Explicit cleanup skips context synchronization when all modules in a partition are already idle and
//! otherwise synchronizes each affected context at most once before releasing its modules.

use std::collections::HashMap;
use std::fmt::{Debug, Formatter};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use crate::artifacts::CudaKernelContentAddress;
use crate::drivers::{CudaContext, CudaDriver, CudaDriverApi, CudaKernelLoadError, CudaLoadedKernel, CudaUnloadError};
use crate::launches::CudaLaunchParameters;
use crate::{
    CudaComputeCapability, CudaDevicePointer, CudaKernelArtifact, CudaKernelLaunch, CudaKernelResources, CudaStream,
    CudaTensorMap, CudaTensorMapLayout, CudaVersion, Error, ffi,
};

/// Resource limits applied independently to each CUDA context and device kernel cache partition.
///
/// Artifact bytes are a deterministic proxy for loaded module resources because the CUDA Driver API does not expose the
/// actual memory occupied by a loaded module. The byte count excludes the optional terminating NUL of a PTX image so
/// both encodings of the same image cost the same. The default retains up to 128 entries representing up to 256 MiB of
/// source artifact bytes for each context and device pair. These limits bound modules owned by the launcher, including
/// modules being loaded or retired. A failed unload ends ownership, though device memory may remain allocated until the
/// external owner destroys the context.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct CudaKernelCacheLimits {
    /// Maximum loaded modules retained for one CUDA context and device pair.
    maximum_entries_per_context_device: usize,

    /// Maximum source artifact bytes represented by loaded modules for one CUDA context and device pair.
    maximum_artifact_bytes_per_context_device: usize,
}

impl CudaKernelCacheLimits {
    /// Creates positive per-context and device entry and artifact byte limits.
    ///
    /// # Parameters
    ///
    ///   - `maximum_entries_per_context_device`: Maximum loaded modules retained for one CUDA context and device pair.
    ///   - `maximum_artifact_bytes_per_context_device`: Maximum source artifact bytes represented by those modules.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] if either limit is zero.
    pub fn new(
        maximum_entries_per_context_device: usize,
        maximum_artifact_bytes_per_context_device: usize,
    ) -> Result<Self, Error> {
        if maximum_entries_per_context_device == 0 {
            return Err(Error::invalid_argument("CUDA kernel cache entries per context/device must be positive"));
        }
        if maximum_artifact_bytes_per_context_device == 0 {
            return Err(Error::invalid_argument(
                "CUDA kernel cache artifact bytes per context/device must be positive",
            ));
        }

        Ok(Self { maximum_entries_per_context_device, maximum_artifact_bytes_per_context_device })
    }

    /// Returns the maximum number of loaded modules retained for one CUDA context and device pair.
    pub const fn maximum_entries_per_context_device(self) -> usize {
        self.maximum_entries_per_context_device
    }

    /// Returns the maximum source artifact bytes represented by loaded modules for one CUDA context and device pair.
    pub const fn maximum_artifact_bytes_per_context_device(self) -> usize {
        self.maximum_artifact_bytes_per_context_device
    }
}

impl Default for CudaKernelCacheLimits {
    fn default() -> Self {
        Self {
            maximum_entries_per_context_device: DEFAULT_KERNEL_CACHE_CAPACITY_PER_CONTEXT_DEVICE,
            maximum_artifact_bytes_per_context_device: DEFAULT_KERNEL_CACHE_ARTIFACT_BYTES_PER_CONTEXT_DEVICE,
        }
    }
}

/// Cumulative kernel cache activity observed by one [`CudaKernelLauncher`].
///
/// A snapshot obtained during concurrent cache activity may observe the individual lock-free counters at slightly
/// different instants.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct CudaKernelCacheStatistics {
    /// Number of lookups that reused a loaded module and function.
    hits: u64,

    /// Number of lookups that did not find a loaded module and function.
    misses: u64,

    /// Number of loaded modules successfully removed by least recently used eviction.
    evictions: u64,

    /// Number of retired modules whose release the driver did not confirm.
    uncertain_unloads: u64,
}

impl CudaKernelCacheStatistics {
    /// Returns the cumulative cache hit count.
    pub const fn hits(self) -> u64 {
        self.hits
    }

    /// Returns the cumulative cache miss count.
    pub const fn misses(self) -> u64 {
        self.misses
    }

    /// Returns the cumulative successful eviction count.
    pub const fn evictions(self) -> u64 {
        self.evictions
    }

    /// Returns the number of retired modules whose release the driver did not confirm. This includes modules left for
    /// context teardown when a private graph could not be destroyed.
    pub const fn uncertain_unloads(self) -> u64 {
        self.uncertain_unloads
    }
}

/// CUDA Driver API launcher with context, device, and artifact keyed module ownership and bounded caching.
///
/// The required CUDA version is supplied by the artifact producer or framework integration, and the launcher rejects an
/// older NVIDIA driver before resolving or invoking any operational entry points.
///
/// Call [`Self::shutdown`], [`Self::clear`], [`Self::clear_context`], or [`Self::clear_current_context`] before
/// destroying any external runtime whose context was observed during preload, preparation or launch. This unloads
/// cached modules while their contexts remain live. Dropping the launcher runs the same unload path for any remaining
/// cached modules and therefore requires their owning contexts to still be live at drop time. Cleanup failures
/// encountered during drop are recorded for [`Error::take_cleanup_errors`], and any module whose driver unload fails is
/// retired by the launcher and reclaimed when the external owner later destroys the context.
///
/// Caller-owned graphs must not reference modules owned by this launcher. Passing a capturing stream to
/// [`Self::preload`], [`Self::prepare`] or [`Self::launch`] returns an error before cache mutation. The launcher checks
/// only that stream. When completed stream events prove every module in a partition idle, cleanup unloads its modules
/// without calling `cuCtxSynchronize`, otherwise synchronizing that partition's context once. Because `cuModuleUnload`
/// itself interacts with CUDA stream capture, callers must exclude stream capture across any context whose cached
/// modules are being unloaded, even on drop. Other launchers may continue to submit work using their own modules in
/// those contexts. A context synchronization can also wait for such unrelated work.
///
/// A miss can return [`Error::Unavailable`] when retaining the requested image would exceed a limit and no idle module
/// can be retired. Completed stream events make modules eligible for eviction. If the driver failed to record an event,
/// use [`Self::clear_context`], [`Self::clear_current_context`], or [`Self::clear`] to synchronize and release that
/// module. A cold load or symbol lookup can block inside the CUDA driver, so integrations needing warm submissions can
/// call [`Self::preload`] ahead of execution or [`Self::prepare`] when the launch arguments are available.
pub struct CudaKernelLauncher {
    /// Minimum driver version requested by this owner.
    cuda_version: CudaVersion,

    /// Driver whose library remains loaded through final cleanup.
    driver: Arc<dyn CudaDriverApi>,

    /// Independent partitions for externally owned contexts and devices.
    kernels: Mutex<HashMap<CudaKernelCacheScope, Arc<CudaKernelCache>>>,

    /// Hard bounds on module ownership in one partition.
    limits: CudaKernelCacheLimits,

    /// Whether explicit shutdown has permanently disabled preloads, preparation and submissions.
    is_shutdown: bool,

    /// Number of lookups that reused a cached module and function.
    cache_hits: AtomicU64,

    /// Number of lookups that did not find a cached module and function.
    cache_misses: AtomicU64,

    /// Number of modules successfully removed by least recently used eviction.
    cache_evictions: AtomicU64,

    /// Number of retired modules whose release the driver did not confirm.
    uncertain_unloads: AtomicU64,
}

impl CudaKernelLauncher {
    /// Loads a CUDA Driver API compatible with `cuda_version` and constructs a launcher with a bounded default cache.
    ///
    /// # Errors
    ///
    /// Returns an error if the requested driver or one of its required entry points is unavailable.
    pub fn new(cuda_version: CudaVersion) -> Result<Self, Error> {
        Self::with_cache_limits(cuda_version, CudaKernelCacheLimits::default())
    }

    /// Loads a compatible driver and constructs a launcher with limits for each context and device.
    ///
    /// # Errors
    ///
    /// Returns an error if the requested driver or one of its required entry points is unavailable.
    pub fn with_cache_limits(cuda_version: CudaVersion, limits: CudaKernelCacheLimits) -> Result<Self, Error> {
        let driver = Arc::new(CudaDriver::load(cuda_version)?);
        Ok(Self::with_driver_for_version(cuda_version, driver, limits))
    }

    /// Initializes cache ownership around a loaded driver.
    fn with_driver_for_version(
        cuda_version: CudaVersion,
        driver: Arc<dyn CudaDriverApi>,
        limits: CudaKernelCacheLimits,
    ) -> Self {
        Self {
            cuda_version,
            driver,
            kernels: Mutex::default(),
            limits,
            is_shutdown: false,
            cache_hits: AtomicU64::new(0),
            cache_misses: AtomicU64::new(0),
            cache_evictions: AtomicU64::new(0),
            uncertain_unloads: AtomicU64::new(0),
        }
    }

    /// Returns the CUDA version required by this launcher.
    pub fn cuda_version(&self) -> CudaVersion {
        self.cuda_version
    }

    /// Returns a lock-free snapshot of cumulative kernel cache activity.
    pub fn cache_statistics(&self) -> CudaKernelCacheStatistics {
        CudaKernelCacheStatistics {
            hits: self.cache_hits.load(Ordering::Relaxed),
            misses: self.cache_misses.load(Ordering::Relaxed),
            evictions: self.cache_evictions.load(Ordering::Relaxed),
            uncertain_unloads: self.uncertain_unloads.load(Ordering::Relaxed),
        }
    }

    /// Encodes `layout` for the array at `pointer`, producing a tensor map that a kernel takes by value.
    ///
    /// The encoding depends on the device, so make the context of the launch current on this thread first. The driver
    /// only records the address and does not access the array. You can reuse the map for any number of launches and
    /// graph captures while the array stays at this address, including with other launchers.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] if the layout or the alignment of the array violates a requirement of
    /// [`CudaTensorMapLayout`]. Also returns an error if no context is current, the device does not support tensor maps
    /// or the driver rejects the layout.
    pub fn encode_tensor_map<'o>(
        &self,
        pointer: CudaDevicePointer<'o>,
        layout: &CudaTensorMapLayout,
    ) -> Result<CudaTensorMap<'o>, Error> {
        // SAFETY: The address becomes part of the opaque map, which borrows the allocation for the same lifetime.
        let address = unsafe { pointer.to_c_api() }.addr() as u64;
        Ok(CudaTensorMap::new(pointer, self.driver.encode_tensor_map(address, layout)?))
    }

    /// Validates, loads, and caches `artifact` in the current context of `stream` without launching it.
    ///
    /// Preloading warms the per-context and device module cache ahead of [`Self::launch`] so the subsequent submission
    /// avoids cold driver module loading and symbol resolution. Passing a capturing stream returns an error before
    /// cache mutation.
    ///
    /// # Errors
    ///
    /// Returns an error if the launcher has been shut down, `stream` does not belong to the current context or is
    /// capturing, `artifact` is incompatible with the device, cache capacity is unavailable, or module loading fails.
    /// The loaded function must also support the launch that `artifact` requests, as described on [`Self::resources`].
    ///
    /// # Safety
    ///
    /// `artifact` must contain a complete, trusted CUDA image suitable for loading with `cuModuleLoadDataEx`. The
    /// driver receives a pointer without a byte count, and artifact validation cannot prove the image is complete.
    ///
    /// `stream` and its owning CUDA context must remain live throughout the call, and every external runtime owning an
    /// observed context must remain alive until that context is released via [`Self::clear_context`],
    /// [`Self::clear_current_context`], [`Self::clear`], or [`Self::shutdown`], or until the launcher is dropped.
    /// Callers must exclude stream capture across the context during cold module loading and unloading, including
    /// cleanup on drop, and must not retain CUDA graph references to launcher-managed modules. This unsafe boundary
    /// supports warming modules in externally owned CUDA contexts.
    pub unsafe fn preload(&self, artifact: &CudaKernelArtifact, stream: CudaStream<'_>) -> Result<(), Error> {
        // SAFETY: The caller upholds the same requirements.
        unsafe { self.resources(artifact, stream) }.map(|_| ())
    }

    /// Returns the resources that `artifact` requests and those that the driver reports for its loaded function.
    ///
    /// This function loads and caches the module like [`Self::preload`]. Use it to compare the registers, spills and
    /// shared memory of the actual machine code with what its compiler planned for.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::preload`], which include the following conflicts between the request and the
    /// loaded function:
    ///
    ///   - The block has more threads than the function supports.
    ///   - The declared [cluster](CudaKernelArtifact::with_cluster) differs from the required one or does not divide
    ///     the grid.
    ///   - The function must run in clusters but does not fix their shape, as with the PTX `.explicitcluster` directive
    ///     alone. Launches cannot supply a shape.
    ///
    /// This function accepts a cluster with more blocks than the device supports. CUDA rejects it only at submission,
    /// so [`Self::launch`] returns [`Error::Submission`].
    ///
    /// # Safety
    ///
    /// The caller must uphold the requirements of [`Self::preload`]. This function supports inspecting modules in
    /// externally owned CUDA contexts.
    pub unsafe fn resources(
        &self,
        artifact: &CudaKernelArtifact,
        stream: CudaStream<'_>,
    ) -> Result<CudaKernelResources, Error> {
        if self.is_shutdown {
            return Err(Error::unavailable("CUDA kernel launcher has been shut down"));
        }

        // SAFETY: `stream` is a live non-default stream handle supplied under this function's safety contract.
        let stream = unsafe { stream.to_c_api() }.cast();

        // SAFETY: The caller supplies a trusted image, keeps the stream and context live, and excludes capture during
        // module loading and unloading.
        let (_, resources) = unsafe { self.resolve_kernel(artifact, stream)? };

        Ok(resources)
    }

    /// Prepares `artifact` for a concrete launch without executing kernels or copying device data.
    ///
    /// This includes the module loading and caching of [`Self::preload`]. It also validates the frame and, for eligible
    /// shifted inputs, uploads the private section graph on the supplied stream. This lets CUDA map graph scratch
    /// during setup. Other frames need no upload. Preparation never changes the application's memory pool settings.
    ///
    /// Call this once during initialization for each kernel and stream. Each call requests a fresh upload for an
    /// eligible graph. It can block inside CUDA but does not wait for completion. Synchronize the stream to finish
    /// preparation before timing. A subsequent [`Self::launch`] on the same stream rebinds the graph to its own
    /// arguments, which may differ from `launch`. Module eviction, reclamation of an idle stream's graph or different
    /// scratch requirements can make further setup necessary.
    ///
    /// # Errors
    ///
    /// Returns an error if the launcher is shut down, the frame or stream is invalid, the module cannot be loaded or
    /// cached, the loaded function does not [support](Self::resources) the requested launch, or graph construction,
    /// upload or completion recording fails. Even on failure, preparation never submits the kernel.
    ///
    /// # Safety
    ///
    /// The trusted image, ABI, arguments, stream, context ownership and capture exclusion must satisfy
    /// [`Self::launch`]'s requirements. Keep the stream and device allocations live through any pending upload,
    /// including after an error. This function supports preparing externally owned CUDA resources whose lifetimes and
    /// allocation bounds the launcher cannot verify.
    pub unsafe fn prepare(&self, artifact: &CudaKernelArtifact, launch: &CudaKernelLaunch<'_>) -> Result<(), Error> {
        // SAFETY: The caller supplies a trusted artifact and live frame in the current context.
        let stream = unsafe { launch.stream().to_c_api() }.cast();
        let (kernel, mut parameters) = unsafe { self.resolve_launch(artifact, launch, stream)? };

        // SAFETY: The frame was validated and the module stays borrowed through upload and event recording.
        unsafe { self.driver.prepare(&kernel, artifact.launch_dimensions(), stream, &mut parameters) }
    }

    /// Enqueues `artifact` on the CUDA stream stored in `launch`.
    ///
    /// Success reports enqueue completion while GPU execution continues asynchronously. Module loading and symbol
    /// lookup are cached per unique CUDA context and device pair and artifact content address. The stream must belong
    /// to the current context, and passing a capturing stream returns an error before any cache mutation. Every launch
    /// checks architecture compatibility. To admit a new module, the launcher queries CUDA events on each stream that
    /// used a potential victim, returning [`Error::Unavailable`] before enqueueing if every victim is busy. Ryft issues
    /// no fence in this path, though a cold module load or symbol lookup can block inside CUDA.
    ///
    /// When the cuTile compiler splits a whole-array map across blocks, the launcher checks the input and output
    /// address ranges. It preserves partially overlapping inputs on the launch stream, using ordered sections for large
    /// contiguous maps when possible. Each section needs a temporary copy only if its own input and output overlap. The
    /// launcher can reuse a private graph for that kernel and stream, updating the copy and kernel arguments on each
    /// submission. The graph allocates scratch before its first copy and frees it after its final kernel. CUDA can
    /// retain backing memory for reuse across stream waits and even after graph destruction. The launcher leaves the
    /// application's memory pool settings unchanged. Disjoint storage and exact in-place aliases keep a single launch
    /// without a copy.
    ///
    /// # Errors
    ///
    /// Returns an error if the launcher has been shut down, the stream in `launch` does not belong to the current
    /// context or is capturing, `artifact` is incompatible with the device, `launch` arguments are invalid, cache
    /// capacity is unavailable, the loaded function does not [support](Self::resources) the requested launch,
    /// or the driver reports a failure. Input snapshots require stream-ordered device allocation and support
    /// [pointer alignment](CudaKernelArtifact::pointer_alignment) up to 256 bytes. A failed copy prevents submission
    /// of the corresponding kernel and any remaining sections. [`Error::Submission`] means at least one kernel may have
    /// been enqueued and retrying could repeat writes.
    ///
    /// # Safety
    ///
    /// The image must meet the loading requirements of [`Self::preload`]. The declared ABI must match the kernel's
    /// actual signature exactly, including parameter count, sizes, and representations. Artifact and launch validation
    /// cannot prove this correspondence or the memory safety of executable device code. Every argument must satisfy the
    /// kernel's requirements for allocation bounds, alignment, access permissions, aliasing, and cross-stream ordering.
    /// The launcher checks addresses against the alignment that the artifact declares. Each [`CudaTensorMap`] must have
    /// been encoded for the device of the launch.
    ///
    /// For automatically split maps, use the compiler's artifact and a single virtual mapping of any shared bytes.
    /// Distinct addresses for the same physical storage can hide overlap. Prevent concurrent submissions from inserting
    /// conflicting work on this stream throughout all copies and sections. Keep all asynchronously accessed resources
    /// valid through GPU completion, even after an error because earlier copies may be pending.
    ///
    /// Every external runtime owning an observed context must remain alive until that context is successfully released
    /// by [`Self::clear_context`] or [`Self::clear_current_context`], until [`Self::clear`] or [`Self::shutdown`]
    /// succeeds, or until the launcher is dropped. Retained context handles cannot encode external ownership in Rust.
    ///
    /// The launcher checks the supplied stream for capture. After this check the caller must prevent capture on that
    /// stream and exclude capture on other streams of the launch context, because cold module loading and unloading
    /// interact with capture. Caller-owned graphs must not reference modules owned by this launcher. During cleanup,
    /// the caller must exclude capture across every context whose cached modules are unloaded, including when the
    /// launcher is dropped. Cleanup has the corresponding requirements documented on [`Self::clear_context`],
    /// [`Self::clear_current_context`], [`Self::clear`], and [`Self::shutdown`]. This unsafe boundary supports
    /// integration with externally owned CUDA contexts, streams, and device allocations.
    pub unsafe fn launch(&self, artifact: &CudaKernelArtifact, launch: &CudaKernelLaunch<'_>) -> Result<(), Error> {
        // SAFETY: The caller supplies a trusted artifact and live frame in the current context.
        let stream = unsafe { launch.stream().to_c_api() }.cast();
        let (kernel, mut parameters) = unsafe { self.resolve_launch(artifact, launch, stream)? };

        // SAFETY: `kernel` remains borrowed through enqueue and event record while `parameters` borrows `launch`, and
        // the caller upholds the kernel ABI and argument validity contracts.
        unsafe { self.driver.launch(&kernel, artifact.launch_dimensions(), stream, &mut parameters) }
    }

    /// Unloads every cached module across all partitions while leaving the launcher available for future launches.
    ///
    /// Each partition activates its context once, skips `cuCtxSynchronize` when all modules in the partition are
    /// already proven idle via completed stream events, synchronizes at most once otherwise, unloads every module in
    /// the partition, and restores the previous context once. Call this function before destroying the external
    /// runtimes that own contexts observed during preload, preparation or launch.
    ///
    /// # Errors
    ///
    /// Returns every failure during cleanup. If context activation or synchronization fails, the partition remains
    /// available for retry. If destroying a private graph fails, its module is left for context teardown.
    ///
    /// # Safety
    ///
    /// Every external runtime owning a retained context must remain alive, and no stream in any retained context with
    /// cached modules may be capturing a CUDA graph. This function is exposed for integrations that control their
    /// externally owned contexts' lifecycles.
    pub unsafe fn clear(&mut self) -> Result<(), Error> {
        self.clear_scope(None)
    }

    /// Unloads cached modules belonging to the current context identified by `stream`.
    ///
    /// A successful call releases this launcher's ownership obligations for the selected context until a subsequent
    /// [`Self::preload`], [`Self::prepare`] or [`Self::launch`] observes it again.
    ///
    /// # Errors
    ///
    /// Returns an error if the supplied stream cannot be used in the current context, or the failures from
    /// synchronizing or unloading its modules. Only modules that have yet to be passed to unload can be retried.
    ///
    /// # Safety
    ///
    /// The selected context and stream must remain alive throughout this call, and no stream in that context may be
    /// capturing a CUDA graph while cached modules are unloaded. This function supports releasing one externally owned
    /// runtime from a launcher before that runtime destroys its context while other retained contexts obey
    /// [`Self::launch`]'s contract.
    pub unsafe fn clear_context(&mut self, stream: CudaStream<'_>) -> Result<(), Error> {
        // SAFETY: The caller guarantees `stream` and its owning context remain alive and non-capturing throughout
        // `clear_context`.
        let context = unsafe { self.driver.context_for_stream(stream.to_c_api().cast())? };
        self.clear_scope(Some(CudaKernelCacheScope::from(context)))
    }

    /// Unloads cached modules belonging to the CUDA context currently bound to the calling host thread.
    ///
    /// A successful call releases this launcher's ownership obligations for the current context without requiring a
    /// stream handle, until a subsequent [`Self::preload`], [`Self::prepare`] or [`Self::launch`] observes it again.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] when no CUDA context is bound to the calling thread, or any driver failures
    /// from querying, synchronizing, or unloading its modules.
    ///
    /// # Safety
    ///
    /// The current CUDA context must remain alive throughout this call, and no stream in that context may be capturing
    /// a CUDA graph while cached modules are unloaded. This function exposes stream-free context teardown for
    /// integrations that manage raw CUDA contexts directly.
    pub unsafe fn clear_current_context(&mut self) -> Result<(), Error> {
        let context = self.driver.current_context()?;
        self.clear_scope(Some(CudaKernelCacheScope::from(context)))
    }

    /// Permanently disables future preloads, preparation and launches, then unloads every cached module.
    ///
    /// Partitions that could not be activated or synchronized remain available for a cleanup retry. Call this function
    /// before destroying external runtimes that own contexts observed during preload, preparation or launch.
    ///
    /// # Errors
    ///
    /// Returns the cleanup failures from [`Self::clear`]. Further preloads, preparation and launches remain disabled.
    ///
    /// # Safety
    ///
    /// Every external runtime owning a retained context must remain alive, and no stream in any retained context with
    /// cached modules may be capturing a CUDA graph. This function exposes deterministic cleanup for integrations
    /// controlling external resource lifecycles and has the same cleanup obligations as [`Self::clear`].
    pub unsafe fn shutdown(&mut self) -> Result<(), Error> {
        self.is_shutdown = true;

        // SAFETY: `shutdown` carries the exact same context-liveness and capture-exclusion preconditions as `clear`.
        unsafe { self.clear() }
    }

    /// Validates the frame before touching the cache, then packs the arguments for preparation or submission.
    ///
    /// # Safety
    ///
    /// `stream` must be the live stream of `launch`. The caller must uphold [`Self::preload`]'s requirements.
    unsafe fn resolve_launch<'o>(
        &self,
        artifact: &CudaKernelArtifact,
        launch: &'o CudaKernelLaunch<'_>,
        stream: *mut ffi::CUstream_st,
    ) -> Result<(Arc<CudaLoadedKernel>, CudaLaunchParameters<'o>), Error> {
        if self.is_shutdown {
            return Err(Error::unavailable("CUDA kernel launcher has been shut down"));
        }
        launch.validate(artifact)?;

        // SAFETY: The caller supplies a trusted image and excludes capture during module loading and eviction.
        let (kernel, _) = unsafe { self.resolve_kernel(artifact, stream)? };

        Ok((kernel, CudaLaunchParameters::new(artifact, launch)?))
    }

    /// Validates stream ownership, device compatibility, and module residency for `artifact` on `stream`, and checks
    /// the launch that it requests against the loaded function.
    ///
    /// # Safety
    ///
    /// The caller must uphold the image, stream, and context requirements of [`Self::preload`].
    unsafe fn resolve_kernel(
        &self,
        artifact: &CudaKernelArtifact,
        stream: *mut ffi::CUstream_st,
    ) -> Result<(Arc<CudaLoadedKernel>, CudaKernelResources), Error> {
        // SAFETY: The caller guarantees `stream` is a live non-default CUDA stream in a live context.
        let context = unsafe { self.driver.context_for_stream(stream)? };
        let scope = CudaKernelCacheScope::from(context);
        let cache = {
            let mut kernels = self.kernels.lock().unwrap_or_else(PoisonError::into_inner);
            kernels.entry(scope).or_default().clone()
        };

        // Query the partition's immutable device property outside the map lock.
        let capability = match cache.capability.get() {
            Some(capability) => capability,
            None => {
                let capability = self.driver.device_compute_capability(context.device())?;
                cache.capability.get_or_init(|| capability)
            }
        };
        artifact.validate_device_compatibility(context.device(), *capability)?;

        // SAFETY: The partition belongs to the current context. The caller supplies a trusted image and excludes stream
        // capture during loading and eviction.
        let kernel = unsafe { self.kernel(&cache, context, artifact)? };
        let resources = kernel.resources(artifact)?;

        Ok((kernel, resources))
    }

    /// Obtains a borrow of a resident module, or joins the one load responsible for this image.
    ///
    /// # Safety
    ///
    /// `cache` must belong to the live, current `context`. The caller must uphold the image and capture requirements of
    /// [`Self::preload`].
    unsafe fn kernel(
        &self,
        cache: &CudaKernelCache,
        context: CudaContext,
        artifact: &CudaKernelArtifact,
    ) -> Result<Arc<CudaLoadedKernel>, Error> {
        /// Releases an in-flight load slot and wakes waiters if the loading thread unwinds before completing.
        struct InFlightLoadGuard<'o> {
            /// Cache partition owning the single-flight entry.
            cache: &'o CudaKernelCache,

            /// Content address of the module being loaded.
            address: CudaKernelContentAddress,

            /// Shared result cell observed by concurrent waiters.
            load: Arc<OnceLock<Result<Arc<CudaLoadedKernel>, Error>>>,

            /// Whether normal completion already published the result and removed the loading entry.
            completed: bool,
        }

        impl Drop for InFlightLoadGuard<'_> {
            fn drop(&mut self) {
                if !self.completed {
                    let mut state = self.cache.state.lock().unwrap_or_else(PoisonError::into_inner);
                    self.load.get_or_init(|| Err(Error::internal("CUDA kernel load aborted unexpectedly")));
                    state.loading.remove(&self.address);
                }
            }
        }

        let address = artifact.content_address();
        let mut guard = {
            let mut state = cache.state.lock().unwrap_or_else(PoisonError::into_inner);
            let used = state.next_use();

            if let Some(entry) = state.entries.get_mut(&address) {
                self.cache_hits.fetch_add(1, Ordering::Relaxed);
                entry.last_used = used;
                return Ok(entry.kernel.clone());
            }

            if let Some(load) = state.loading.get(&address).cloned() {
                drop(state);
                let result = load.wait().clone();
                if result.is_ok() {
                    self.cache_hits.fetch_add(1, Ordering::Relaxed);
                } else {
                    self.cache_misses.fetch_add(1, Ordering::Relaxed);
                }
                return result;
            }

            self.cache_misses.fetch_add(1, Ordering::Relaxed);
            let load = Arc::new(OnceLock::new());
            state.loading.insert(address, load.clone());
            InFlightLoadGuard { cache, address, load, completed: false }
        };

        // One admission at a time per partition accounts for all retiring and loading handles. A cache hit never takes
        // this lock, and no driver calls are made with either map lock held.
        let _admission = cache.admission.lock().unwrap_or_else(PoisonError::into_inner);
        let result = self.make_cache_space(cache, artifact.image().len()).and_then(|()| {
            // SAFETY: The caller guarantees a complete, trusted image and a current context free of capture.
            unsafe { self.driver.load_kernel(context, artifact) }.map(Arc::new).map_err(|error| match error {
                CudaKernelLoadError::NoModule(error) => error,
                CudaKernelLoadError::Uncertain(error) => {
                    self.uncertain_unloads.fetch_add(1, Ordering::Relaxed);
                    error
                }
            })
        });

        let mut state = cache.state.lock().unwrap_or_else(PoisonError::into_inner);
        if let Ok(kernel) = &result {
            let last_used = state.next_use();
            state.entries.insert(address, CudaKernelCacheEntry { kernel: kernel.clone(), last_used });
        }

        // Existing waiters keep their own reference and receive this result even if a later attempt has started.
        guard.load.get_or_init(|| result.clone());
        state.loading.remove(&address);
        guard.completed = true;
        result
    }

    /// Retires enough idle modules in least recently used order to admit the requested image.
    fn make_cache_space(&self, cache: &CudaKernelCache, bytes: usize) -> Result<(), Error> {
        if bytes > self.limits.maximum_artifact_bytes_per_context_device {
            return Err(Error::unavailable(format!(
                "CUDA kernel artifact contains {bytes} bytes, exceeding the per-context/device cache budget \
                 of {} bytes",
                self.limits.maximum_artifact_bytes_per_context_device,
            )));
        }

        let mut candidates = {
            let state = cache.state.lock().unwrap_or_else(PoisonError::into_inner);
            if state.has_capacity(self.limits, bytes) {
                return Ok(());
            }

            state
                .entries
                .iter()
                .filter(|(_, entry)| Arc::strong_count(&entry.kernel) == 1)
                .map(|(&key, entry)| (entry.last_used, key, entry.kernel.clone()))
                .collect::<Vec<_>>()
        };
        candidates.sort_unstable_by_key(|(last_used, _, _)| *last_used);

        for (last_used, key, kernel) in candidates {
            if !self.driver.is_idle(&kernel)? {
                continue;
            }

            {
                let mut state = cache.state.lock().unwrap_or_else(PoisonError::into_inner);

                // A submission may have borrowed, enqueued, and released this module since the query started, and the
                // access clock detects that case even when the reference count is already back at two.
                if state.entries.get(&key).is_none_or(|entry| entry.last_used != last_used)
                    || Arc::strong_count(&kernel) != 2
                {
                    continue;
                }

                state.entries.remove(&key);
            }

            // SAFETY: `self.driver.is_idle(&kernel)` confirmed completion, `state.entries.remove(&key)` together with
            // `Arc::strong_count(&kernel) == 2` proved no concurrent borrow occurred, the owning context is current,
            // and `_admission` serializes module ownership changes while the caller excludes stream capture.
            match unsafe { self.driver.unload_kernel(&kernel) } {
                Ok(()) => {
                    self.cache_evictions.fetch_add(1, Ordering::Relaxed);
                }
                Err(CudaUnloadError::Uncertain(error)) => {
                    self.uncertain_unloads.fetch_add(1, Ordering::Relaxed);
                    return Err(error);
                }
                Err(CudaUnloadError::Unloaded(error)) => {
                    self.cache_evictions.fetch_add(1, Ordering::Relaxed);
                    return Err(error);
                }
            }

            if cache.state.lock().unwrap_or_else(PoisonError::into_inner).has_capacity(self.limits, bytes) {
                return Ok(());
            }
        }

        Err(Error::unavailable(
            "CUDA kernel cache partition is full and all cached modules in that context/device are in use",
        ))
    }

    /// Releases every owned module in the selected partitions, retaining only handles never passed to unload.
    fn clear_scope(&mut self, scope: Option<CudaKernelCacheScope>) -> Result<(), Error> {
        let partitions = {
            let kernels = self.kernels.lock().unwrap_or_else(PoisonError::into_inner);
            kernels
                .iter()
                .filter(|&(&key, _)| scope.is_none_or(|target| target == key))
                .map(|(&key, cache)| (key, cache.clone()))
                .collect::<Vec<_>>()
        };

        let mut errors = Vec::new();
        for (_, cache) in partitions {
            let _admission = cache.admission.lock().unwrap_or_else(PoisonError::into_inner);
            let entries = {
                let mut state = cache.state.lock().unwrap_or_else(PoisonError::into_inner);
                state.entries.drain().collect::<Vec<_>>()
            };
            if entries.is_empty() {
                continue;
            }

            let context = entries[0].1.kernel.context();
            let kernels = entries.iter().map(|(_, entry)| entry.kernel.as_ref()).collect::<Vec<_>>();

            // SAFETY: The caller keeps the context live and excludes capture across it. Only this launcher can submit
            // these private modules, and exclusive access rules out any concurrent submission of them. The driver
            // checks the completion events and synchronizes if needed before unloading the batch.
            let outcome = unsafe { self.driver.unload_kernels(context, &kernels) };
            let uncertain = outcome.uncertain_unloads();
            if uncertain > 0 {
                self.uncertain_unloads.fetch_add(uncertain, Ordering::Relaxed);
            }

            let retained = outcome.retained();
            errors.extend(outcome.into_error());
            if retained {
                let mut state = cache.state.lock().unwrap_or_else(PoisonError::into_inner);
                for (address, entry) in entries {
                    state.entries.entry(address).or_insert(entry);
                }
            }
        }

        self.kernels.lock().unwrap_or_else(PoisonError::into_inner).retain(|&key, cache| {
            if scope.is_some_and(|target| target != key) {
                return true;
            }
            let state = cache.state.lock().unwrap_or_else(PoisonError::into_inner);
            !state.entries.is_empty() || !state.loading.is_empty()
        });

        Error::combine(errors).map_or(Ok(()), Err)
    }
}

impl Debug for CudaKernelLauncher {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        let partition_count = self.kernels.lock().unwrap_or_else(PoisonError::into_inner).len();
        formatter
            .debug_struct("CudaKernelLauncher")
            .field("cuda_version", &self.cuda_version)
            .field("limits", &self.limits)
            .field("partition_count", &partition_count)
            .field("is_shutdown", &self.is_shutdown)
            .field("cache_statistics", &self.cache_statistics())
            .finish()
    }
}

impl Drop for CudaKernelLauncher {
    fn drop(&mut self) {
        // SAFETY: `preload`, `prepare` and `launch` require retained contexts to remain live through cleanup and their
        // owners to exclude capture during module unload, including on drop.
        if let Err(error) = unsafe { self.clear() } {
            error.record_cleanup_error();
        }
    }
}

/// Default maximum cached entries in one context and device partition.
const DEFAULT_KERNEL_CACHE_CAPACITY_PER_CONTEXT_DEVICE: usize = 128;

/// Default source byte budget in one context and device partition.
const DEFAULT_KERNEL_CACHE_ARTIFACT_BYTES_PER_CONTEXT_DEVICE: usize = 256 * 1024 * 1024;

/// Identifies an independently budgeted partition without retaining its external context handle.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct CudaKernelCacheScope {
    /// Process-unique identity of the context.
    context_id: u64,

    /// Device associated with the context.
    device: i32,
}

impl From<CudaContext> for CudaKernelCacheScope {
    fn from(context: CudaContext) -> Self {
        Self { context_id: context.id(), device: context.device() }
    }
}

/// Coordinates admission separately from the map used by every submission.
#[derive(Default)]
struct CudaKernelCache {
    /// Static device property shared by every hit and miss in this partition.
    capability: OnceLock<CudaComputeCapability>,

    /// Serializes transfers of module ownership so in-flight loads and retirements fit the partition's limits.
    admission: Mutex<()>,

    /// Module borrows and single-flight results, accessed only in short critical sections.
    state: Mutex<CudaKernelCacheState>,
}

/// Published modules and waiters for loads that have started.
#[derive(Default)]
struct CudaKernelCacheState {
    /// Modules available for submissions by content address.
    entries: HashMap<CudaKernelContentAddress, CudaKernelCacheEntry>,

    /// Result for all concurrent callers that missed the same address.
    loading: HashMap<CudaKernelContentAddress, Arc<OnceLock<Result<Arc<CudaLoadedKernel>, Error>>>>,

    /// Logical clock that distinguishes hits before and after an idle query.
    use_index: u64,
}

impl CudaKernelCacheState {
    /// Assigns a new access stamp under the partition's map lock.
    fn next_use(&mut self) -> u64 {
        self.use_index = self.use_index.wrapping_add(1);
        self.use_index
    }

    /// Returns whether this partition can admit another module of `bytes` under exclusive admission.
    fn has_capacity(&self, limits: CudaKernelCacheLimits, bytes: usize) -> bool {
        self.entries.len() < limits.maximum_entries_per_context_device()
            && limits.maximum_artifact_bytes_per_context_device().checked_sub(bytes).is_some_and(|remaining| {
                self.entries
                    .values()
                    .fold(0usize, |total, entry| total.saturating_add(entry.kernel.artifact_bytes()))
                    <= remaining
            })
    }
}

/// Module owned by a cache partition together with its last submission stamp.
struct CudaKernelCacheEntry {
    /// Prevents unloading while a host thread enqueues and records completion.
    kernel: Arc<CudaLoadedKernel>,

    /// Orders candidates and detects submissions racing an idle query.
    last_used: u64,
}

#[cfg(test)]
pub(crate) mod tests {
    use std::backtrace::Backtrace;
    use std::collections::HashSet;
    use std::ffi::{CStr, c_void};
    use std::process::Command;
    use std::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize};
    use std::sync::mpsc::{self, Receiver, Sender};
    use std::thread::JoinHandle;
    use std::time::{Duration, Instant};

    use indoc::{formatdoc, indoc};
    use libloading::Library;
    use pretty_assertions::assert_eq;

    use crate::drivers::CudaBatchUnloadOutcome;
    use crate::drivers::tests::module_id;
    use crate::launches::tests::{largest_layouts, test_device_pointer, test_stream};
    use crate::tests::{CLEANUP_ERROR_TEST_LOCK, test_artifact, test_artifact_with_bytes, test_cubin, test_resources};
    use crate::{
        CudaArtifactFormat, CudaKernelAbi, CudaKernelArgument, CudaKernelGraph, CudaKernelLaunchDimensions,
        CudaKernelParameterType, CudaScalarType,
    };

    use super::*;

    /// Constructs a launcher backed by a deterministic test driver and entry capacity.
    fn test_launcher(driver: Arc<dyn CudaDriverApi>, cache_capacity_per_context_device: usize) -> CudaKernelLauncher {
        let limits = CudaKernelCacheLimits::new(
            cache_capacity_per_context_device,
            DEFAULT_KERNEL_CACHE_ARTIFACT_BYTES_PER_CONTEXT_DEVICE,
        )
        .unwrap();
        test_launcher_with_limits(driver, limits)
    }

    /// Constructs a launcher backed by a deterministic test driver and explicit cache limits.
    fn test_launcher_with_limits(driver: Arc<dyn CudaDriverApi>, limits: CudaKernelCacheLimits) -> CudaKernelLauncher {
        CudaKernelLauncher::with_driver_for_version(CudaVersion::new(12, 9).unwrap(), driver, limits)
    }

    /// Constructs a launcher backed by a deterministic test driver for `cuda_version`.
    #[cfg(any(feature = "xla", all(feature = "ptx", feature = "kernels")))]
    pub(crate) fn test_launcher_for_version(cuda_version: CudaVersion) -> CudaKernelLauncher {
        CudaKernelLauncher::with_driver_for_version(
            cuda_version,
            Arc::new(TestCudaDriver::default()),
            CudaKernelCacheLimits::default(),
        )
    }

    /// Counts resident entries across all context and device partitions of `launcher`.
    fn cached_kernel_count(launcher: &CudaKernelLauncher) -> usize {
        let kernels = launcher.kernels.lock().unwrap_or_else(PoisonError::into_inner);
        kernels
            .values()
            .map(|cache| cache.state.lock().unwrap_or_else(PoisonError::into_inner).entries.len())
            .sum()
    }

    /// Values copied synchronously from the launch argument pointer array.
    #[derive(Clone, Debug, PartialEq)]
    enum RecordedArgument {
        DevicePointer(usize),
        I32(i32),
        F64(f64),
    }

    /// Bounded rendezvous that pauses a driver operation while a competing launch exercises the cache.
    struct TestLaunchGate {
        /// Notifies the controlling test that the operation reached the gate.
        started: Sender<()>,

        /// Releases the driver after the competing cache operation finishes.
        resume: Receiver<()>,
    }

    impl TestLaunchGate {
        /// Pauses the next operation at this gate and leaves later operations free to proceed.
        fn pause_once(gate: &Mutex<Option<Self>>) {
            let gate = gate.lock().unwrap().take();
            if let Some(gate) = gate {
                gate.started.send(()).unwrap();
                gate.resume.recv_timeout(Duration::from_secs(5)).unwrap();
            }
        }
    }

    /// Exercises cache policy at the driver trait boundary while native call details are covered in `drivers::tests`.
    struct TestCudaDriver {
        context_id: AtomicU64,
        device: AtomicI32,
        current_context_is_null: AtomicBool,
        context_matches_stream: AtomicBool,
        stream_is_capturing: AtomicBool,
        context_from_stream: AtomicBool,
        load_count: AtomicUsize,
        prepare_count: AtomicUsize,
        launch_count: AtomicUsize,
        unload_count: AtomicUsize,
        fail_after_module_load: AtomicBool,
        panic_on_load: AtomicBool,
        fail_unload: AtomicBool,
        fail_unload_event_cleanup: AtomicBool,
        compute_capability: Mutex<CudaComputeCapability>,
        supported_architecture: Mutex<String>,
        required_cluster: Mutex<Option<[u32; 3]>>,
        parameter_types: Mutex<Vec<CudaKernelParameterType>>,
        recorded_arguments: Mutex<Vec<RecordedArgument>>,
        recorded_launch: Mutex<Option<(CudaKernelLaunchDimensions, usize)>>,
        unloaded_modules: Mutex<Vec<usize>>,
        unload_contexts: Mutex<Vec<u64>>,
        fail_launch: AtomicBool,
        fail_unload_context: AtomicU64,
        launch_gate: Mutex<Option<TestLaunchGate>>,
        load_gate: Mutex<Option<TestLaunchGate>>,
        idle_gate: Mutex<Option<TestLaunchGate>>,
        hold_submissions: AtomicBool,
        outstanding: Mutex<HashSet<(usize, usize)>>,
        synchronized_contexts: Mutex<Vec<u64>>,
    }

    impl Default for TestCudaDriver {
        fn default() -> Self {
            Self {
                context_id: AtomicU64::new(1),
                device: AtomicI32::new(0),
                current_context_is_null: AtomicBool::new(false),
                context_matches_stream: AtomicBool::new(true),
                stream_is_capturing: AtomicBool::new(false),
                context_from_stream: AtomicBool::new(false),
                load_count: AtomicUsize::new(0),
                prepare_count: AtomicUsize::new(0),
                launch_count: AtomicUsize::new(0),
                unload_count: AtomicUsize::new(0),
                fail_after_module_load: AtomicBool::new(false),
                panic_on_load: AtomicBool::new(false),
                fail_unload: AtomicBool::new(false),
                fail_unload_event_cleanup: AtomicBool::new(false),
                compute_capability: Mutex::new(CudaComputeCapability::new(10, 0).unwrap()),
                supported_architecture: Mutex::new("sm_100".to_string()),
                required_cluster: Mutex::default(),
                parameter_types: Mutex::new(Vec::new()),
                recorded_arguments: Mutex::new(Vec::new()),
                recorded_launch: Mutex::new(None),
                unloaded_modules: Mutex::new(Vec::new()),
                unload_contexts: Mutex::new(Vec::new()),
                fail_launch: AtomicBool::new(false),
                fail_unload_context: AtomicU64::new(0),
                launch_gate: Mutex::new(None),
                load_gate: Mutex::new(None),
                idle_gate: Mutex::new(None),
                hold_submissions: AtomicBool::new(false),
                outstanding: Mutex::default(),
                synchronized_contexts: Mutex::default(),
            }
        }
    }

    impl CudaDriverApi for TestCudaDriver {
        fn current_context(&self) -> Result<CudaContext, Error> {
            if self.current_context_is_null.load(Ordering::SeqCst) {
                return Err(Error::invalid_argument("the current CUDA context is a null pointer"));
            }
            Ok(CudaContext::new(
                16usize as *mut _,
                self.context_id.load(Ordering::SeqCst),
                self.device.load(Ordering::SeqCst),
            ))
        }

        unsafe fn context_for_stream(&self, stream: *mut ffi::CUstream_st) -> Result<CudaContext, Error> {
            if self.stream_is_capturing.load(Ordering::SeqCst) {
                return Err(Error::unavailable("CUDA kernel launches on capturing streams are unsupported"));
            }
            if !self.context_matches_stream.load(Ordering::SeqCst) {
                return Err(Error::invalid_argument("the CUDA stream does not belong to the current CUDA context"));
            }
            if self.context_from_stream.load(Ordering::SeqCst) {
                // Streams model distinct contexts where odd stream handles live on device 1 and even ones on device 0.
                let stream = stream as u64;
                return Ok(CudaContext::new(stream as usize as *mut _, stream, (stream % 2) as i32));
            }

            self.current_context()
        }

        fn device_compute_capability(&self, _device: i32) -> Result<CudaComputeCapability, Error> {
            Ok(*self.compute_capability.lock().unwrap())
        }

        fn encode_tensor_map(
            &self,
            address: u64,
            _layout: &CudaTensorMapLayout,
        ) -> Result<ffi::CudaTensorMapDescriptor, Error> {
            Ok(ffi::CudaTensorMapDescriptor([address; 16]))
        }

        unsafe fn load_kernel(
            &self,
            context: CudaContext,
            artifact: &CudaKernelArtifact,
        ) -> Result<CudaLoadedKernel, CudaKernelLoadError> {
            if artifact.bytes().ends_with(b"malformed") {
                return Err(CudaKernelLoadError::NoModule(Error::invalid_argument(
                    "CUDA driver rejected a malformed cubin",
                )));
            }

            if artifact.target_architecture() != self.supported_architecture.lock().unwrap().as_str() {
                return Err(CudaKernelLoadError::NoModule(Error::Driver {
                    operation: "cuModuleLoadDataEx".to_string(),
                    code: 209,
                    name: "CUDA_ERROR_NO_BINARY_FOR_GPU".to_string(),
                    message: "no kernel image is available for execution on the device".to_string(),
                    backtrace: Backtrace::capture().to_string(),
                }));
            }

            let module = self.load_count.fetch_add(1, Ordering::SeqCst) + 1;
            let kernel = CudaLoadedKernel::new(
                context,
                module as *mut _,
                module as *mut _,
                artifact.image().len(),
                test_resources(artifact, *self.required_cluster.lock().unwrap()),
            );

            TestLaunchGate::pause_once(&self.load_gate);
            assert!(!self.panic_on_load.load(Ordering::SeqCst), "injected CUDA kernel load panic");
            if self.fail_after_module_load.load(Ordering::SeqCst) {
                let load_error = Error::internal("injected CUDA symbol lookup failure");
                return match unsafe { self.unload_kernel(&kernel) } {
                    Ok(()) => Err(CudaKernelLoadError::NoModule(load_error)),
                    Err(CudaUnloadError::Uncertain(error)) => {
                        Err(CudaKernelLoadError::Uncertain(Error::combine(vec![load_error, error]).unwrap()))
                    }
                    Err(CudaUnloadError::Unloaded(_)) => {
                        unreachable!("mock rollback unloads an unlaunched module without events")
                    }
                };
            }

            Ok(kernel)
        }

        unsafe fn prepare(
            &self,
            kernel: &CudaLoadedKernel,
            dimensions: CudaKernelLaunchDimensions,
            stream: *mut ffi::CUstream_st,
            parameters: &mut CudaLaunchParameters<'_>,
        ) -> Result<(), Error> {
            let _ = (kernel, dimensions, stream, parameters);
            self.prepare_count.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }

        unsafe fn launch(
            &self,
            kernel: &CudaLoadedKernel,
            dimensions: CudaKernelLaunchDimensions,
            stream: *mut ffi::CUstream_st,
            parameters: &mut CudaLaunchParameters<'_>,
        ) -> Result<(), Error> {
            let parameters = parameters.as_mut_ptr();
            TestLaunchGate::pause_once(&self.launch_gate);
            *self.recorded_launch.lock().unwrap() = Some((dimensions, stream as usize));
            if self.fail_launch.load(Ordering::SeqCst) {
                return Err(Error::internal("injected CUDA kernel launch failure"));
            }

            let parameter_types = self.parameter_types.lock().unwrap();
            assert_eq!(parameters.is_null(), parameter_types.is_empty());
            let mut recorded_arguments = Vec::with_capacity(parameter_types.len());
            for (index, parameter_type) in parameter_types.iter().enumerate() {
                // The production driver receives the same pointer array and synchronously copies each launch value.
                let parameter = unsafe { *parameters.add(index) };
                recorded_arguments.push(match parameter_type {
                    CudaKernelParameterType::DevicePointer => {
                        RecordedArgument::DevicePointer(unsafe { *(parameter as *const *mut c_void) } as usize)
                    }
                    CudaKernelParameterType::Scalar(CudaScalarType::I32) => {
                        RecordedArgument::I32(unsafe { *(parameter as *const i32) })
                    }
                    CudaKernelParameterType::Scalar(CudaScalarType::F64) => {
                        RecordedArgument::F64(unsafe { *(parameter as *const f64) })
                    }
                    other => panic!("unsupported test parameter type `{other:?}`"),
                });
            }
            *self.recorded_arguments.lock().unwrap() = recorded_arguments;

            if self.hold_submissions.load(Ordering::SeqCst) {
                self.outstanding.lock().unwrap().insert((module_id(kernel), stream as usize));
            }
            self.launch_count.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }

        fn is_idle(&self, kernel: &CudaLoadedKernel) -> Result<bool, Error> {
            let idle = !self.outstanding.lock().unwrap().iter().any(|(module, _)| *module == module_id(kernel));
            TestLaunchGate::pause_once(&self.idle_gate);
            Ok(idle)
        }

        unsafe fn unload_kernel(&self, kernel: &CudaLoadedKernel) -> Result<(), CudaUnloadError> {
            let module = module_id(kernel);
            self.unload_count.fetch_add(1, Ordering::SeqCst);
            assert!(self.is_idle(kernel).unwrap(), "attempted to retire a busy module");
            let mut retired = self.unloaded_modules.lock().unwrap();
            assert!(!retired.contains(&module), "module passed to unload twice");
            retired.push(module);

            if self.fail_unload.load(Ordering::SeqCst) {
                Err(CudaUnloadError::Uncertain(Error::internal(format!(
                    "injected CUDA module {module} unload failure",
                ))))
            } else if self.fail_unload_event_cleanup.load(Ordering::SeqCst) {
                Err(CudaUnloadError::Unloaded(Error::internal("injected CUDA event cleanup failure")))
            } else {
                Ok(())
            }
        }

        unsafe fn unload_kernels(&self, context: CudaContext, kernels: &[&CudaLoadedKernel]) -> CudaBatchUnloadOutcome {
            if kernels.is_empty() {
                return CudaBatchUnloadOutcome::new(false, 0, None);
            }
            let context_id = context.id();
            self.unload_contexts.lock().unwrap().push(context_id);
            let all_idle = kernels.iter().all(|kernel| self.is_idle(kernel).unwrap());
            if !all_idle {
                self.synchronized_contexts.lock().unwrap().push(context_id);
                if self.fail_unload_context.load(Ordering::SeqCst) == context_id {
                    return CudaBatchUnloadOutcome::new(
                        true,
                        0,
                        Some(Error::internal("injected CUDA context synchronization failure")),
                    );
                }

                for kernel in kernels {
                    let module = module_id(kernel);
                    self.outstanding.lock().unwrap().retain(|(id, _)| *id != module);
                }
            } else if self.fail_unload_context.load(Ordering::SeqCst) == context_id {
                return CudaBatchUnloadOutcome::new(
                    true,
                    0,
                    Some(Error::internal("injected CUDA context activation failure")),
                );
            }

            let mut uncertain_unloads = 0;
            let mut errors = Vec::new();
            for kernel in kernels {
                match unsafe { self.unload_kernel(kernel) } {
                    Ok(()) => {}
                    Err(CudaUnloadError::Uncertain(error)) => {
                        uncertain_unloads += 1;
                        errors.push(error);
                    }
                    Err(CudaUnloadError::Unloaded(error)) => {
                        errors.push(error);
                    }
                }
            }

            CudaBatchUnloadOutcome::new(false, uncertain_unloads, Error::combine(errors))
        }
    }

    /// Verifies the allowed driver startup failures and the exact diagnostic on unsupported platforms.
    fn assert_driver_load_error(error: Error) {
        if cfg!(all(any(target_os = "linux", target_os = "windows"), target_pointer_width = "64")) {
            assert!(matches!(error, Error::Unavailable { .. } | Error::Driver { .. }));
        } else {
            assert!(matches!(
                error,
                Error::Unavailable { message, .. }
                    if message == format!("the CUDA Driver API is unavailable on `{}`", std::env::consts::OS),
            ));
        }
    }

    /// Creates an empty execution frame on the default synthetic stream.
    fn test_launch() -> CudaKernelLaunch<'static> {
        test_launch_on_stream(16)
    }

    /// Creates an empty execution frame on a selected synthetic stream.
    fn test_launch_on_stream(stream: usize) -> CudaKernelLaunch<'static> {
        CudaKernelLaunch::new(test_stream(stream), Vec::new())
    }

    /// Starts a launch and pauses its driver at the chosen gate until the test releases it.
    fn start_blocked_launch(
        launcher: &Arc<CudaKernelLauncher>,
        gate: &Mutex<Option<TestLaunchGate>>,
        artifact: &CudaKernelArtifact,
        stream: usize,
    ) -> (JoinHandle<Result<(), Error>>, Sender<()>) {
        let (started, ready) = mpsc::channel();
        let (resume, release) = mpsc::channel();
        *gate.lock().unwrap() = Some(TestLaunchGate { started, resume: release });
        let launcher = launcher.clone();
        let artifact = artifact.clone();
        let thread = std::thread::spawn(move || unsafe { launcher.launch(&artifact, &test_launch_on_stream(stream)) });
        ready.recv_timeout(Duration::from_secs(5)).unwrap();
        (thread, resume)
    }

    /// Waits for a peer to borrow the in-flight result before allowing a paused load to finish.
    fn wait_for_load_waiter(launcher: &CudaKernelLauncher, artifact: &CudaKernelArtifact) {
        let cache = launcher.kernels.lock().unwrap().values().next().unwrap().clone();
        let address = artifact.content_address();
        let deadline = Instant::now() + Duration::from_secs(4);

        // The cache and loading thread each hold one reference. The third belongs to the waiter.
        while Arc::strong_count(&cache.state.lock().unwrap().loading[&address]) < 3 {
            assert!(Instant::now() < deadline, "peer failed to join the in-flight load");
            std::thread::yield_now();
        }
    }

    /// Fails promptly if publishing a load result or unwinding the loader fails to wake its waiter.
    fn join_waiter(waiter: JoinHandle<Result<(), Error>>) -> Result<(), Error> {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !waiter.is_finished() {
            assert!(Instant::now() < deadline, "waiter did not finish after the loader exited");
            std::thread::yield_now();
        }
        waiter.join().unwrap()
    }

    /// Owned CUDA context, stream, and output allocation used only by hardware driver tests.
    ///
    /// Each fixture creates a separate context so tests can run concurrently without sharing capture state. Launchers
    /// are explicitly shut down before fixture destruction, and every output read first synchronizes the stream.
    pub(crate) struct TestContext {
        /// Keeps test-only entry points loaded until all resources have been destroyed.
        library: Library,

        /// CUDA context owned by this fixture.
        context: *mut c_void,

        /// Context current before this fixture was constructed.
        previous_context: *mut c_void,

        /// Non-blocking stream owned by this fixture.
        stream: *mut c_void,

        /// Device allocation containing one native-endian `u32`.
        output: u64,

        /// Compute capability of the selected device.
        capability: u32,
    }

    impl TestContext {
        /// Creates an isolated context on device zero when a supported CUDA device is available.
        pub(crate) fn new() -> Option<Self> {
            if !cfg!(all(target_os = "linux", target_pointer_width = "64")) {
                eprintln!("skipping CUDA execution test on unsupported platform `{}`", std::env::consts::OS);
                return None;
            }

            // Each symbol's concrete type below follows the installed CUDA Driver API declaration.
            unsafe {
                let library = match Library::new("libcuda.so.1") {
                    Ok(library) => library,
                    Err(error) => {
                        eprintln!("skipping CUDA execution test because the NVIDIA driver is unavailable ({error})");
                        return None;
                    }
                };

                let initialize = load::<unsafe extern "C" fn(u32) -> i32>(&library, c"cuInit");
                match initialize(0) {
                    0 => {}
                    100 => {
                        eprintln!("skipping CUDA execution test because no CUDA device is present");
                        return None;
                    }
                    status => panic!("CUDA initialization failed with status {status}"),
                }

                let get_version = load::<unsafe extern "C" fn(*mut i32) -> i32>(&library, c"cuDriverGetVersion");
                let mut version = 0;
                assert_eq!(get_version(&mut version), 0);
                if version < 12_000 {
                    eprintln!("skipping CUDA execution test because CUDA 12.0 or newer is required");
                    return None;
                }

                let get_device = load::<unsafe extern "C" fn(*mut i32, i32) -> i32>(&library, c"cuDeviceGet");
                let mut device = -1;
                assert_eq!(get_device(&mut device, 0), 0);
                let get_attribute =
                    load::<unsafe extern "C" fn(*mut i32, i32, i32) -> i32>(&library, c"cuDeviceGetAttribute");
                let mut major = 0;
                let mut minor = 0;
                assert_eq!(get_attribute(&mut major, 75, device), 0);
                assert_eq!(get_attribute(&mut minor, 76, device), 0);
                if major < 8 {
                    eprintln!("skipping CUDA execution test because compute capability 8.0 or newer is required");
                    return None;
                }

                let get_current = load::<unsafe extern "C" fn(*mut *mut c_void) -> i32>(&library, c"cuCtxGetCurrent");
                let mut previous_context = std::ptr::null_mut();
                assert_eq!(get_current(&mut previous_context), 0);
                let create_context =
                    load::<unsafe extern "C" fn(*mut *mut c_void, u32, i32) -> i32>(&library, c"cuCtxCreate_v2");
                let mut context = std::ptr::null_mut();
                assert_eq!(create_context(&mut context, 0, device), 0);

                let create_stream =
                    load::<unsafe extern "C" fn(*mut *mut c_void, u32) -> i32>(&library, c"cuStreamCreate");
                let mut stream = std::ptr::null_mut();
                assert_eq!(create_stream(&mut stream, 1), 0);

                let allocate = load::<unsafe extern "C" fn(*mut u64, usize) -> i32>(&library, c"cuMemAlloc_v2");
                let mut output = 0;
                assert_eq!(allocate(&mut output, size_of::<u32>()), 0);

                Some(Self {
                    library,
                    context,
                    previous_context,
                    stream,
                    output,
                    capability: (major * 10 + minor) as u32,
                })
            }
        }

        /// Returns the device's compute capability encoded as ten times the major version plus the minor version.
        pub(crate) fn capability(&self) -> u32 {
            self.capability
        }

        /// Borrows the fixture's explicitly owned non-default stream.
        pub(crate) fn stream(&self) -> CudaStream<'_> {
            // SAFETY: This fixture owns the stream and its current context throughout the borrow.
            unsafe { CudaStream::from_c_api(self.stream) }.unwrap()
        }

        /// Looks up a graph test entry point in the fixture's driver.
        ///
        /// # Safety
        ///
        /// `T` must match the named CUDA function's signature. The pointer must only be used while the fixture lives.
        #[cfg(feature = "cutile")]
        pub(crate) unsafe fn load<T: Copy>(&self, name: &CStr) -> T {
            // SAFETY: The caller preserves the signature and lifetime required by `load`.
            unsafe { load(&self.library, name) }
        }

        /// Borrows the output allocation.
        fn output(&self) -> CudaDevicePointer<'_> {
            // SAFETY: This fixture owns the allocation throughout the borrow.
            unsafe { CudaDevicePointer::from_c_api(self.output as usize as *mut c_void) }.unwrap()
        }

        /// Borrows the output allocation and copies a scalar into a launch frame.
        fn launch(&self, value: u32) -> CudaKernelLaunch<'_> {
            CudaKernelLaunch::new(self.stream(), [self.output().into(), CudaKernelArgument::from(value)])
        }

        /// Copies `values` to a new allocation that lives until the fixture destroys its context.
        pub(crate) fn allocate<T: Copy>(&self, values: &[T]) -> CudaDevicePointer<'_> {
            // SAFETY: The context is current, the output slot holds a device address, and the context owns the
            // allocation throughout the borrow.
            let pointer = unsafe {
                let allocate = load::<unsafe extern "C" fn(*mut u64, usize) -> i32>(&self.library, c"cuMemAlloc_v2");
                let mut address = 0;
                assert_eq!(allocate(&mut address, size_of_val(values)), 0);
                CudaDevicePointer::from_c_api(address as usize as *mut c_void).unwrap()
            };

            self.write(pointer, values);
            pointer
        }

        /// Replaces the contents of an allocation between completed launches.
        fn write<T: Copy>(&self, pointer: CudaDevicePointer<'_>, values: &[T]) {
            // SAFETY: The caller supplies an allocation of at least the size of `values`. The context waits for any
            // staged part of the copy.
            unsafe {
                let copy =
                    load::<unsafe extern "C" fn(u64, *const c_void, usize) -> i32>(&self.library, c"cuMemcpyHtoD_v2");
                assert_eq!(copy(pointer.to_c_api().addr() as u64, values.as_ptr().cast(), size_of_val(values)), 0);
                let synchronize = load::<unsafe extern "C" fn() -> i32>(&self.library, c"cuCtxSynchronize");
                assert_eq!(synchronize(), 0);
            }
        }

        /// Synchronizes execution, checks completion state, and copies the output to host memory.
        fn read(&self) -> u32 {
            let [value] = self.read_array(self.output());
            value
        }

        /// Synchronizes execution and copies an allocation with `N` elements to host memory.
        pub(crate) fn read_array<const N: usize>(&self, pointer: CudaDevicePointer<'_>) -> [u32; N] {
            self.read_vec(pointer, N).try_into().unwrap()
        }

        /// Synchronizes execution and copies the first `count` elements of an allocation to host memory.
        pub(crate) fn read_vec<T: Copy + Default>(&self, pointer: CudaDevicePointer<'_>, count: usize) -> Vec<T> {
            self.synchronize();
            let mut values = vec![T::default(); count];

            // SAFETY: The caller supplies an allocation of at least `count` elements in the current context.
            unsafe {
                let copy =
                    load::<unsafe extern "C" fn(*mut c_void, u64, usize) -> i32>(&self.library, c"cuMemcpyDtoH_v2");
                let address = pointer.to_c_api().addr() as u64;
                assert_eq!(copy(values.as_mut_ptr().cast(), address, size_of_val(values.as_slice())), 0);
            }
            values
        }

        /// Waits until all launches have finished and checks the completion state of the stream.
        pub(crate) fn synchronize(&self) {
            // SAFETY: This fixture owns the stream, and its context is current.
            unsafe {
                let synchronize =
                    load::<unsafe extern "C" fn(*mut c_void) -> i32>(&self.library, c"cuStreamSynchronize");
                assert_eq!(synchronize(self.stream), 0);
                let query = load::<unsafe extern "C" fn(*mut c_void) -> i32>(&self.library, c"cuStreamQuery");
                assert_eq!(query(self.stream), 0);
            }
        }
    }

    impl Drop for TestContext {
        fn drop(&mut self) {
            // Tests shut launchers down before this fixture, and cleanup failures must fail the GPU test.
            unsafe {
                if std::thread::panicking() {
                    // A sticky device error may have caused the original panic, and context destruction also frees the
                    // stream and device allocation without masking the original panic.
                    if let Ok(destroy) =
                        self.library.get::<unsafe extern "C" fn(*mut c_void) -> i32>(b"cuCtxDestroy_v2\0")
                    {
                        destroy(self.context);
                    }
                    if let Ok(restore) =
                        self.library.get::<unsafe extern "C" fn(*mut c_void) -> i32>(b"cuCtxSetCurrent\0")
                    {
                        restore(self.previous_context);
                    }
                    return;
                }

                let synchronize = load::<unsafe extern "C" fn() -> i32>(&self.library, c"cuCtxSynchronize");
                assert_eq!(synchronize(), 0);
                let free = load::<unsafe extern "C" fn(u64) -> i32>(&self.library, c"cuMemFree_v2");
                assert_eq!(free(self.output), 0);

                let destroy_stream =
                    load::<unsafe extern "C" fn(*mut c_void) -> i32>(&self.library, c"cuStreamDestroy_v2");
                assert_eq!(destroy_stream(self.stream), 0);
                let destroy_context =
                    load::<unsafe extern "C" fn(*mut c_void) -> i32>(&self.library, c"cuCtxDestroy_v2");
                assert_eq!(destroy_context(self.context), 0);

                let set_current = load::<unsafe extern "C" fn(*mut c_void) -> i32>(&self.library, c"cuCtxSetCurrent");
                assert_eq!(set_current(self.previous_context), 0);
            }
        }
    }

    /// Loads a test-only CUDA entry point.
    ///
    /// # Safety
    ///
    /// `T` must be the exact function pointer type of `name`, and the library must outlive all uses of the pointer.
    unsafe fn load<T: Copy>(library: &Library, name: &CStr) -> T {
        *unsafe { library.get::<T>(name.to_bytes_with_nul()) }.unwrap()
    }

    /// Creates the two-parameter ABI shared by the small GPU kernels.
    fn test_abi() -> CudaKernelAbi {
        CudaKernelAbi::new(
            "ryft.gpu-test",
            1,
            [CudaKernelParameterType::DevicePointer, CudaKernelParameterType::Scalar(CudaScalarType::U32)],
        )
        .unwrap()
    }

    /// Creates a PTX kernel that adds the grid width and optionally uses the last word of a 64 KiB shared memory
    /// allocation. Only the single thread in block zero writes to the output.
    fn test_ptx(shared_memory: bool) -> CudaKernelArtifact {
        test_ptx_with_body(
            if shared_memory {
                "st.shared.u32 [scratch+65532], value; ld.shared.u32 value, [scratch+65532];"
            } else {
                ""
            },
            if shared_memory { 65_536 } else { 0 },
        )
    }

    /// Creates the kernel of [`test_ptx`] with the statements `body`, which can replace `value`.
    fn test_ptx_with_body(body: &str, dynamic_shared_memory_bytes: u32) -> CudaKernelArtifact {
        let source = format!(
            indoc! {"
                .version 8.0
                .target sm_80
                .address_size 64
                .extern .shared .align 4 .b8 scratch[];
                .visible .entry add_grid_width(.param .u64 output, .param .u32 input) {{
                    .reg .u64 address;
                    .reg .u32 value, block_index, grid_width;
                    .reg .pred skip;
                    mov.u32 block_index, %ctaid.x;
                    setp.ne.u32 skip, block_index, 0;
                    @skip ret;
                    ld.param.u64 address, [output];
                    ld.param.u32 value, [input];
                    {body}
                    mov.u32 grid_width, %nctaid.x;
                    add.u32 value, value, grid_width;
                    st.global.u32 [address], value;
                    ret;
                }}
            "},
            body = body,
        );

        CudaKernelArtifact::new(
            CudaArtifactFormat::Ptx,
            source.into_bytes(),
            "add_grid_width",
            "compute_80",
            CudaKernelLaunchDimensions::new([1; 3], [1; 3], dynamic_shared_memory_bytes).unwrap(),
            test_abi(),
        )
        .unwrap()
    }

    /// Wraps the PTX `source` of the entry `symbol`, which runs one thread in each of `blocks` blocks.
    fn test_ptx_with_blocks(
        source: &str,
        symbol: &str,
        blocks: u32,
        parameters: impl Into<Box<[CudaKernelParameterType]>>,
    ) -> CudaKernelArtifact {
        CudaKernelArtifact::new(
            CudaArtifactFormat::Ptx,
            source.as_bytes(),
            symbol,
            "compute_90",
            CudaKernelLaunchDimensions::from_1d(blocks, 1).unwrap(),
            CudaKernelAbi::new("ryft.gpu-test", 1, parameters).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn test_cuda_kernel_cache_limits_new() {
        assert_eq!(
            CudaKernelCacheLimits::new(3, 4096),
            Ok(CudaKernelCacheLimits {
                maximum_entries_per_context_device: 3,
                maximum_artifact_bytes_per_context_device: 4096,
            }),
        );
        assert!(matches!(
            CudaKernelCacheLimits::new(0, 1),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA kernel cache entries per context/device must be positive",
        ));
        assert!(matches!(
            CudaKernelCacheLimits::new(1, 0),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA kernel cache artifact bytes per context/device must be positive",
        ));
    }

    #[test]
    fn test_cuda_kernel_cache_limits_maximum_entries_per_context_device() {
        assert_eq!(CudaKernelCacheLimits::new(3, 4096).unwrap().maximum_entries_per_context_device(), 3);
    }

    #[test]
    fn test_cuda_kernel_cache_limits_maximum_artifact_bytes_per_context_device() {
        assert_eq!(CudaKernelCacheLimits::new(3, 4096).unwrap().maximum_artifact_bytes_per_context_device(), 4096);
    }

    #[test]
    fn test_cuda_kernel_cache_limits_default() {
        assert_eq!(CudaKernelCacheLimits::default(), CudaKernelCacheLimits::new(128, 256 * 1024 * 1024).unwrap());
    }

    #[test]
    fn test_cuda_kernel_cache_limits_equality_hash_and_debug() {
        let limits = CudaKernelCacheLimits::new(3, 4096).unwrap();
        let other = CudaKernelCacheLimits::new(4, 4096).unwrap();
        assert_eq!(limits, limits);
        assert_ne!(limits, other);

        let map = HashMap::from([(limits, "custom")]);
        assert_eq!(map.get(&limits), Some(&"custom"));
        assert_eq!(map.get(&other), None);
        assert_eq!(
            format!("{limits:?}"),
            "CudaKernelCacheLimits { maximum_entries_per_context_device: 3, \
             maximum_artifact_bytes_per_context_device: 4096 }",
        );
    }

    #[test]
    fn test_cuda_kernel_cache_statistics_hits() {
        assert_eq!(CudaKernelCacheStatistics { hits: 3, misses: 4, evictions: 2, uncertain_unloads: 0 }.hits(), 3);
    }

    #[test]
    fn test_cuda_kernel_cache_statistics_misses() {
        assert_eq!(CudaKernelCacheStatistics { hits: 3, misses: 4, evictions: 2, uncertain_unloads: 0 }.misses(), 4);
    }

    #[test]
    fn test_cuda_kernel_cache_statistics_evictions() {
        assert_eq!(CudaKernelCacheStatistics { hits: 3, misses: 4, evictions: 2, uncertain_unloads: 0 }.evictions(), 2);
    }

    #[test]
    fn test_cuda_kernel_cache_statistics_uncertain_unloads() {
        let statistics = CudaKernelCacheStatistics { uncertain_unloads: 2, ..Default::default() };
        assert_eq!(statistics.uncertain_unloads(), 2);
    }

    #[test]
    fn test_cuda_kernel_cache_statistics_default_equality_hash_and_debug() {
        let default_statistics = CudaKernelCacheStatistics::default();
        let statistics = CudaKernelCacheStatistics { hits: 3, misses: 4, evictions: 2, uncertain_unloads: 1 };
        assert_eq!(
            default_statistics,
            CudaKernelCacheStatistics { hits: 0, misses: 0, evictions: 0, uncertain_unloads: 0 },
        );
        assert_eq!(statistics, statistics);
        assert_ne!(statistics, default_statistics);

        let map = HashMap::from([(statistics, 9)]);
        assert_eq!(map.get(&statistics), Some(&9));
        assert_eq!(map.get(&default_statistics), None);
        assert_eq!(
            format!("{statistics:?}"),
            "CudaKernelCacheStatistics { hits: 3, misses: 4, evictions: 2, uncertain_unloads: 1 }",
        );
    }

    #[test]
    fn test_cuda_kernel_launcher_new() {
        match CudaKernelLauncher::new(CudaVersion::CUDA_12_0) {
            Ok(mut launcher) => {
                assert_eq!(launcher.cuda_version(), CudaVersion::CUDA_12_0);
                assert_eq!(launcher.limits, CudaKernelCacheLimits::default());
                unsafe { launcher.shutdown() }.unwrap();
            }
            Err(error) => assert_driver_load_error(error),
        }
    }

    #[test]
    fn test_cuda_kernel_launcher_new_gpu() {
        let Some(_context) = TestContext::new() else { return };
        let mut launcher = CudaKernelLauncher::new(CudaVersion::CUDA_12_0).unwrap();
        assert_eq!(launcher.cuda_version(), CudaVersion::CUDA_12_0);
        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
    }

    #[test]
    fn test_cuda_kernel_launcher_with_cache_limits() {
        // Driver availability is optional in portable tests while GPU execution tests require success.
        let limits = CudaKernelCacheLimits::new(3, 4096).unwrap();
        match CudaKernelLauncher::with_cache_limits(CudaVersion::CUDA_12_0, limits) {
            Ok(launcher) => assert_eq!(launcher.limits, limits),
            Err(error) => assert_driver_load_error(error),
        }
    }

    #[test]
    fn test_cuda_kernel_launcher_cuda_version() {
        let launcher = CudaKernelLauncher::with_driver_for_version(
            CudaVersion::CUDA_13_0,
            Arc::new(TestCudaDriver::default()),
            CudaKernelCacheLimits::default(),
        );
        assert_eq!(launcher.cuda_version(), CudaVersion::CUDA_13_0);
    }

    #[test]
    fn test_cuda_kernel_launcher_cache_statistics() {
        let driver = Arc::new(TestCudaDriver::default());
        let mut launcher = test_launcher(driver.clone(), 4);
        let artifact = test_artifact(Vec::new());
        let reconstructed_artifact = test_artifact(Vec::new());
        let launch = test_launch();

        assert_eq!(unsafe { launcher.launch(&artifact, &launch) }, Ok(()));
        assert_eq!(unsafe { launcher.launch(&reconstructed_artifact, &launch) }, Ok(()));
        assert_eq!(driver.load_count.load(Ordering::SeqCst), 1);
        assert_eq!(cached_kernel_count(&launcher), 1);
        assert_eq!(launcher.cache_statistics().hits(), 1);
        assert_eq!(launcher.cache_statistics().misses(), 1);
        assert_eq!(launcher.cache_statistics().evictions(), 0);
        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
    }

    #[test]
    fn test_cuda_kernel_launcher_encode_tensor_map() {
        let launcher = test_launcher(Arc::new(TestCudaDriver::default()), 1);
        let layout = CudaTensorMapLayout::new(CudaScalarType::F32, [8], [], [4]);
        let pointer = test_device_pointer(32);
        assert_eq!(
            launcher.encode_tensor_map(pointer, &layout),
            Ok(CudaTensorMap::new(pointer, ffi::CudaTensorMapDescriptor([32; 16]))),
        );
    }

    #[test]
    #[ignore = "requires a CUDA device with compute capability 9.0 or newer"]
    fn test_cuda_kernel_launcher_encode_tensor_map_gpu() {
        let context = TestContext::new().unwrap();
        let mut launcher = CudaKernelLauncher::new(CudaVersion::CUDA_12_0).unwrap();

        // Ryft's checks must not accept a layout at the limits that the driver rejects.
        for layout in largest_layouts() {
            assert_eq!(
                launcher.encode_tensor_map(context.output(), &layout).map(|map| map.pointer()),
                Ok(context.output())
            );
        }
        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
    }

    #[test]
    fn test_cuda_kernel_launcher_preload() {
        let driver = Arc::new(TestCudaDriver::default());
        let mut launcher = test_launcher(driver.clone(), 4);
        let artifact = test_artifact(Vec::new());
        let stream = test_stream(16);

        assert_eq!(unsafe { launcher.preload(&artifact, stream) }, Ok(()));
        assert_eq!(driver.load_count.load(Ordering::SeqCst), 1);
        assert_eq!(driver.launch_count.load(Ordering::SeqCst), 0);
        assert_eq!(cached_kernel_count(&launcher), 1);
        assert_eq!(launcher.cache_statistics().misses(), 1);
        assert_eq!(launcher.cache_statistics().hits(), 0);

        // Repeating `preload` hits the resident module without reloading or launching.
        assert_eq!(unsafe { launcher.preload(&artifact, stream) }, Ok(()));
        assert_eq!(driver.load_count.load(Ordering::SeqCst), 1);
        assert_eq!(driver.launch_count.load(Ordering::SeqCst), 0);
        assert_eq!(launcher.cache_statistics().hits(), 1);

        // Launching the preloaded artifact reuses the cached module without reloading.
        assert_eq!(unsafe { launcher.launch(&artifact, &test_launch()) }, Ok(()));
        assert_eq!(driver.load_count.load(Ordering::SeqCst), 1);
        assert_eq!(driver.launch_count.load(Ordering::SeqCst), 1);
        assert_eq!(launcher.cache_statistics().hits(), 2);

        // Driver-rejected artifacts during `preload` leave no residual cached entry.
        driver.fail_after_module_load.store(true, Ordering::SeqCst);
        let rejected = test_artifact_with_bytes(test_cubin(100, &[8]), Vec::new());
        assert!(matches!(
            unsafe { launcher.preload(&rejected, stream) },
            Err(Error::Internal { message, .. }) if message == "injected CUDA symbol lookup failure",
        ));
        driver.fail_after_module_load.store(false, Ordering::SeqCst);
        assert_eq!(cached_kernel_count(&launcher), 1);

        // Preloading rejects capturing streams and incompatible device targets before cache mutation.
        driver.stream_is_capturing.store(true, Ordering::SeqCst);
        assert!(matches!(
            unsafe { launcher.preload(&artifact, stream) },
            Err(Error::Unavailable { message, .. })
                if message == "CUDA kernel launches on capturing streams are unsupported",
        ));
        driver.stream_is_capturing.store(false, Ordering::SeqCst);

        let wrong_architecture = CudaKernelArtifact::new(
            CudaArtifactFormat::Cubin,
            test_cubin(90, &[1]),
            "kernel",
            "sm_90",
            CudaKernelLaunchDimensions::from_1d(1, 1).unwrap(),
            CudaKernelAbi::new("test", 1, Vec::new()).unwrap(),
        )
        .unwrap();
        assert!(matches!(
            unsafe { launcher.preload(&wrong_architecture, stream) },
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA cubin targets `sm_90`, but CUDA device 0 has compute capability 10.0",
        ));

        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
        assert!(matches!(
            unsafe { launcher.preload(&artifact, stream) },
            Err(Error::Unavailable { message, .. }) if message == "CUDA kernel launcher has been shut down",
        ));
    }

    #[test]
    fn test_cuda_kernel_launcher_preload_concurrent_launch_and_shutdown() {
        // Concurrent `preload` and `launch` share one cold load.
        let driver = Arc::new(TestCudaDriver::default());
        let launcher = Arc::new(test_launcher(driver.clone(), 2));
        let artifact = test_artifact(Vec::new());
        let (started, ready) = mpsc::channel();
        let (resume, release) = mpsc::channel();
        *driver.load_gate.lock().unwrap() = Some(TestLaunchGate { started, resume: release });

        let preload_launcher = launcher.clone();
        let preload_artifact = artifact.clone();
        let preload_thread = std::thread::spawn(move || {
            let stream = test_stream(16);
            unsafe { preload_launcher.preload(&preload_artifact, stream) }
        });
        ready.recv_timeout(Duration::from_secs(5)).unwrap();

        let launch_launcher = launcher.clone();
        let launch_artifact = artifact.clone();
        let launch_thread =
            std::thread::spawn(move || unsafe { launch_launcher.launch(&launch_artifact, &test_launch()) });

        wait_for_load_waiter(&launcher, &artifact);
        resume.send(()).unwrap();
        assert_eq!(preload_thread.join().unwrap(), Ok(()));
        assert_eq!(join_waiter(launch_thread), Ok(()));
        assert_eq!(driver.load_count.load(Ordering::SeqCst), 1);
        assert_eq!(driver.launch_count.load(Ordering::SeqCst), 1);

        // Exclusive `&mut self` teardown unloads the shared module once all concurrent borrows have finished.
        let mut launcher = Arc::into_inner(launcher).unwrap();
        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
        assert_eq!(cached_kernel_count(&launcher), 0);
        assert_eq!(driver.unload_count.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn test_cuda_kernel_launcher_resources() {
        let driver = Arc::new(TestCudaDriver::default());
        *driver.required_cluster.lock().unwrap() = Some([1, 2, 1]);
        let mut launcher = test_launcher(driver.clone(), 4);
        let artifact = test_artifact(Vec::new());
        let stream = test_stream(16);
        assert_eq!(unsafe { launcher.resources(&artifact, stream) }, Ok(test_resources(&artifact, Some([1, 2, 1]))));

        // A variant shares the loaded function but reports its own requests.
        let variant = artifact
            .with_launch_dimensions(CudaKernelLaunchDimensions::new([8, 2, 1], [32, 1, 1], 128).unwrap())
            .with_cluster([1, 2, 1])
            .unwrap();
        assert_eq!(unsafe { launcher.resources(&variant, stream) }, Ok(test_resources(&variant, Some([1, 2, 1]))));
        assert_eq!(driver.load_count.load(Ordering::SeqCst), 1);
        assert_eq!(driver.launch_count.load(Ordering::SeqCst), 0);

        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
        assert!(matches!(
            unsafe { launcher.resources(&artifact, stream) },
            Err(Error::Unavailable { message, .. }) if message == "CUDA kernel launcher has been shut down",
        ));
    }

    #[test]
    fn test_cuda_kernel_launcher_prepare() {
        let driver = Arc::new(TestCudaDriver::default());
        let mut launcher = test_launcher(driver.clone(), 1);
        let artifact = test_artifact(Vec::new());
        let launch = test_launch();

        // Invalid frames and capturing streams must fail before loading a module.
        let invalid = CudaKernelLaunch::new(launch.stream(), [1u32.into()]);
        assert!(matches!(
            unsafe { launcher.prepare(&artifact, &invalid) },
            Err(Error::InvalidArgument { message, .. })
                if message == "invalid argument count for CUDA kernel `test_kernel`: expected 0, got 1",
        ));

        driver.stream_is_capturing.store(true, Ordering::SeqCst);
        assert!(matches!(
            unsafe { launcher.prepare(&artifact, &launch) },
            Err(Error::Unavailable { message, .. })
                if message == "CUDA kernel launches on capturing streams are unsupported",
        ));

        driver.stream_is_capturing.store(false, Ordering::SeqCst);
        assert_eq!(launcher.cache_statistics().misses(), 0);

        assert_eq!(unsafe { launcher.prepare(&artifact, &launch) }, Ok(()));
        assert_eq!(launcher.cache_statistics().misses(), 1);
        assert_eq!(driver.load_count.load(Ordering::SeqCst), 1);
        assert_eq!(driver.prepare_count.load(Ordering::SeqCst), 1);
        assert_eq!(driver.launch_count.load(Ordering::SeqCst), 0);
        assert_eq!(unsafe { launcher.launch(&artifact, &launch) }, Ok(()));
        assert_eq!(launcher.cache_statistics().hits(), 1);
        assert_eq!(driver.launch_count.load(Ordering::SeqCst), 1);

        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
        assert!(matches!(
            unsafe { launcher.prepare(&artifact, &launch) },
            Err(Error::Unavailable { message, .. }) if message == "CUDA kernel launcher has been shut down",
        ));
    }

    #[test]
    fn test_cuda_kernel_launcher_launch() {
        let driver = Arc::new(TestCudaDriver::default());
        *driver.parameter_types.lock().unwrap() = vec![
            CudaKernelParameterType::DevicePointer,
            CudaKernelParameterType::Scalar(CudaScalarType::I32),
            CudaKernelParameterType::Scalar(CudaScalarType::F64),
        ];

        let mut launcher = test_launcher(driver.clone(), 4);
        let artifact = test_artifact(driver.parameter_types.lock().unwrap().clone());
        let stream = test_stream(16);
        let device_pointer = test_device_pointer(0x1234);
        let launch = CudaKernelLaunch::new(
            stream,
            vec![
                CudaKernelArgument::from(device_pointer),
                CudaKernelArgument::from(-7i32),
                CudaKernelArgument::from(3.5f64),
            ],
        );

        assert_eq!(unsafe { launcher.launch(&artifact, &launch) }, Ok(()));
        assert_eq!(
            *driver.recorded_arguments.lock().unwrap(),
            vec![RecordedArgument::DevicePointer(0x1234), RecordedArgument::I32(-7), RecordedArgument::F64(3.5)],
        );
        assert_eq!(*driver.recorded_launch.lock().unwrap(), Some((artifact.launch_dimensions(), 16)));
        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
    }

    #[test]
    fn test_cuda_kernel_launcher_launch_partition_limits() {
        let driver = Arc::new(TestCudaDriver::default());
        let mut launcher = test_launcher(driver.clone(), 1);
        let first_artifact = test_artifact(Vec::new());
        let second_artifact = test_artifact_with_bytes(test_cubin(100, &[4, 5, 6]), Vec::new());
        let third_artifact = test_artifact_with_bytes(test_cubin(100, &[7, 8, 9]), Vec::new());
        let launch = test_launch();

        assert_eq!(unsafe { launcher.launch(&first_artifact, &launch) }, Ok(()));
        driver.context_id.store(2, Ordering::SeqCst);
        driver.device.store(1, Ordering::SeqCst);
        assert_eq!(unsafe { launcher.launch(&second_artifact, &launch) }, Ok(()));
        assert_eq!(cached_kernel_count(&launcher), 2);
        assert_eq!(driver.unload_count.load(Ordering::SeqCst), 0);

        driver.context_id.store(1, Ordering::SeqCst);
        driver.device.store(0, Ordering::SeqCst);
        assert_eq!(unsafe { launcher.launch(&third_artifact, &launch) }, Ok(()));
        assert_eq!(cached_kernel_count(&launcher), 2);
        assert_eq!(driver.unload_count.load(Ordering::SeqCst), 1);
        assert_eq!(launcher.cache_statistics().misses(), 3);
        assert_eq!(launcher.cache_statistics().evictions(), 1);
        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
    }

    #[test]
    fn test_cuda_kernel_launcher_launch_artifact_byte_budget() {
        // Synthetic cubins carry a 64-byte ELF header, so the budget admits one 67-byte or one 68-byte artifact.
        let limits = CudaKernelCacheLimits::new(4, 69).unwrap();
        let driver = Arc::new(TestCudaDriver::default());
        let mut launcher = test_launcher_with_limits(driver.clone(), limits);
        let first_artifact = test_artifact(Vec::new());
        let second_artifact = test_artifact_with_bytes(test_cubin(100, &[4, 5, 6, 7]), Vec::new());
        let oversized_artifact = test_artifact_with_bytes(test_cubin(100, &[8, 9, 10, 11, 12, 13]), Vec::new());
        let launch = test_launch();

        assert_eq!(unsafe { launcher.launch(&first_artifact, &launch) }, Ok(()));
        assert_eq!(unsafe { launcher.launch(&second_artifact, &launch) }, Ok(()));
        assert_eq!(cached_kernel_count(&launcher), 1);
        assert_eq!(driver.unload_count.load(Ordering::SeqCst), 1);
        assert!(matches!(
            unsafe { launcher.launch(&oversized_artifact, &launch) },
            Err(Error::Unavailable { message, .. })
                if message == "CUDA kernel artifact contains 70 bytes, exceeding the per-context/device cache budget \
                               of 69 bytes",
        ));
        assert_eq!(cached_kernel_count(&launcher), 1);
        assert_eq!(launcher.cache_statistics().hits(), 0);
        assert_eq!(launcher.cache_statistics().misses(), 3);
        assert_eq!(launcher.cache_statistics().evictions(), 1);
        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
    }

    #[test]
    fn test_cuda_kernel_launcher_launch_ptx_terminator_at_byte_limit() {
        let [plain, terminated] = [b"ret;".as_slice(), b"ret;\0"].map(|bytes| {
            CudaKernelArtifact::new(
                CudaArtifactFormat::Ptx,
                bytes,
                "kernel",
                "compute_80",
                CudaKernelLaunchDimensions::from_1d(1, 1).unwrap(),
                CudaKernelAbi::new("test", 1, []).unwrap(),
            )
            .unwrap()
        });

        let limits = CudaKernelCacheLimits::new(2, 4).unwrap();
        for (first, second) in [(&plain, &terminated), (&terminated, &plain)] {
            let driver = Arc::new(TestCudaDriver::default());
            *driver.supported_architecture.lock().unwrap() = "compute_80".into();
            let launcher = test_launcher_with_limits(driver.clone(), limits);
            assert_eq!(unsafe { launcher.launch(first, &test_launch()) }, Ok(()));
            assert_eq!(unsafe { launcher.launch(second, &test_launch()) }, Ok(()));
            assert_eq!(driver.load_count.load(Ordering::SeqCst), 1);
            assert_eq!(launcher.cache_statistics().hits(), 1);

            let partitions = launcher.kernels.lock().unwrap();
            let state = partitions.values().next().unwrap().state.lock().unwrap();
            assert_eq!(state.entries[&first.content_address()].kernel.artifact_bytes(), 4);
        }
    }

    #[test]
    fn test_cuda_kernel_launcher_launch_invalid_artifacts() {
        let driver = Arc::new(TestCudaDriver::default());
        let launcher = test_launcher(driver.clone(), 4);
        let dimensions = CudaKernelLaunchDimensions::new([1, 1, 1], [1, 1, 1], 0).unwrap();
        let launch = test_launch();

        // Driver rejection of an image that passed static inspection.
        let malformed = CudaKernelArtifact::new(
            CudaArtifactFormat::Cubin,
            test_cubin(100, b"malformed"),
            "kernel",
            "sm_100",
            dimensions,
            CudaKernelAbi::new("test", 1, Vec::new()).unwrap(),
        )
        .unwrap();
        assert!(matches!(
            unsafe { launcher.launch(&malformed, &launch) },
            Err(Error::InvalidArgument { message, .. }) if message == "CUDA driver rejected a malformed cubin",
        ));

        // A cubin for another SM is rejected before the driver sees it, naming the artifact target and the device.
        let wrong_architecture = CudaKernelArtifact::new(
            CudaArtifactFormat::Cubin,
            test_cubin(90, &[1]),
            "kernel",
            "sm_90",
            dimensions,
            CudaKernelAbi::new("test", 1, Vec::new()).unwrap(),
        )
        .unwrap();
        assert!(matches!(
            unsafe { launcher.launch(&wrong_architecture, &launch) },
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA cubin targets `sm_90`, but CUDA device 0 has compute capability 10.0",
        ));

        // PTX for a newer virtual architecture than the device is rejected before the driver sees it, while PTX for an
        // older one passes the pre-launch check and surfaces the driver diagnostic when the driver rejects it.
        let [newer, older] = ["compute_120", "compute_90"].map(|target| {
            CudaKernelArtifact::new(
                CudaArtifactFormat::Ptx,
                indoc!(".version 8.0").as_bytes().to_vec(),
                "kernel",
                target,
                dimensions,
                CudaKernelAbi::new("test", 1, Vec::new()).unwrap(),
            )
            .unwrap()
        });

        assert!(matches!(
            unsafe { launcher.launch(&newer, &launch) },
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA PTX targets `compute_120`, but CUDA device 0 has compute capability 10.0",
        ));
        assert!(matches!(
            unsafe { launcher.launch(&older, &launch) },
            Err(Error::Driver { code: 209, name, .. }) if name == "CUDA_ERROR_NO_BINARY_FOR_GPU",
        ));
        assert_eq!(driver.load_count.load(Ordering::SeqCst), 0);
        assert_eq!(cached_kernel_count(&launcher), 0);
    }

    #[test]
    fn test_cuda_kernel_launcher_launch_context_identity() {
        let driver = Arc::new(TestCudaDriver::default());
        let mut launcher = test_launcher(driver.clone(), 4);
        let artifact = test_artifact(Vec::new());
        let launch = test_launch();

        driver.context_matches_stream.store(false, Ordering::SeqCst);
        assert!(matches!(
            unsafe { launcher.launch(&artifact, &launch) },
            Err(Error::InvalidArgument { message, .. })
                if message == "the CUDA stream does not belong to the current CUDA context",
        ));
        assert_eq!(driver.load_count.load(Ordering::SeqCst), 0);

        driver.context_matches_stream.store(true, Ordering::SeqCst);
        assert_eq!(unsafe { launcher.launch(&artifact, &launch) }, Ok(()));
        driver.context_id.store(2, Ordering::SeqCst);
        assert_eq!(unsafe { launcher.launch(&artifact, &launch) }, Ok(()));
        assert_eq!(driver.load_count.load(Ordering::SeqCst), 2);
        assert_eq!(cached_kernel_count(&launcher), 2);
        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
    }

    #[test]
    fn test_cuda_kernel_launcher_launch_eviction_event_cleanup_failure() {
        let driver = Arc::new(TestCudaDriver::default());
        let launcher = test_launcher(driver.clone(), 1);
        let first_artifact = test_artifact(Vec::new());
        let second_artifact = test_artifact_with_bytes(test_cubin(100, &[4, 5, 6]), Vec::new());
        let launch = test_launch();

        assert_eq!(unsafe { launcher.launch(&first_artifact, &launch) }, Ok(()));
        driver.fail_unload_event_cleanup.store(true, Ordering::SeqCst);
        assert!(matches!(
            unsafe { launcher.launch(&second_artifact, &launch) },
            Err(Error::Internal { message, .. }) if message == "injected CUDA event cleanup failure",
        ));
        assert_eq!(cached_kernel_count(&launcher), 0);
        assert_eq!(launcher.cache_statistics().misses(), 2);
        assert_eq!(launcher.cache_statistics().evictions(), 1);
        assert_eq!(launcher.cache_statistics().uncertain_unloads(), 0);
    }

    #[test]
    fn test_cuda_kernel_launcher_launch_retires_failed_load_once() {
        let driver = Arc::new(TestCudaDriver::default());
        let mut launcher = test_launcher(driver.clone(), 1);
        driver.fail_after_module_load.store(true, Ordering::SeqCst);
        driver.fail_unload.store(true, Ordering::SeqCst);
        let artifact = test_artifact(Vec::new());

        let Err(Error::Multiple { errors }) = (unsafe { launcher.launch(&artifact, &test_launch()) }) else {
            panic!("expected symbol lookup and rollback failures");
        };
        assert!(matches!(
            errors.as_slice(),
            [Error::Internal { message: first, .. }, Error::Internal { message: second, .. }]
                if first == "injected CUDA symbol lookup failure" && second == "injected CUDA module 1 unload failure",
        ));
        assert_eq!(cached_kernel_count(&launcher), 0);
        assert_eq!(launcher.cache_statistics().uncertain_unloads(), 1);
        assert_eq!(launcher.cache_statistics().evictions(), 0);
        assert!(driver.synchronized_contexts.lock().unwrap().is_empty());

        driver.fail_after_module_load.store(false, Ordering::SeqCst);
        driver.fail_unload.store(false, Ordering::SeqCst);
        assert_eq!(unsafe { launcher.launch(&artifact, &test_launch()) }, Ok(()));
        assert_eq!(unsafe { launcher.clear() }, Ok(()));
        assert_eq!(*driver.unloaded_modules.lock().unwrap(), vec![1, 2]);
    }

    #[test]
    fn test_cuda_kernel_launcher_launch_validates_warm_and_cold_target() {
        let driver = Arc::new(TestCudaDriver::default());
        *driver.compute_capability.lock().unwrap() = CudaComputeCapability::new(8, 0).unwrap();
        *driver.supported_architecture.lock().unwrap() = "compute_80".into();
        let launcher = test_launcher(driver.clone(), 2);
        let [unsupported, supported] = ["compute_90", "compute_80"].map(|target| {
            CudaKernelArtifact::new(
                CudaArtifactFormat::Ptx,
                b".version 8.0".to_vec(),
                "example",
                target,
                CudaKernelLaunchDimensions::new([1; 3], [1; 3], 0).unwrap(),
                CudaKernelAbi::new("example", 1, Vec::new()).unwrap(),
            )
            .unwrap()
        });

        let launch = test_launch();
        let cold = unsafe { launcher.launch(&unsupported, &launch) };
        let message = "CUDA PTX targets `compute_90`, but CUDA device 0 has compute capability 8.0";
        assert!(matches!(cold, Err(Error::InvalidArgument { message: ref reason, .. }) if reason == message));

        assert_eq!(unsafe { launcher.launch(&supported, &launch) }, Ok(()));
        let hot = unsafe { launcher.launch(&unsupported, &launch) };
        assert!(matches!(hot, Err(Error::InvalidArgument { message: ref reason, .. }) if reason == message));
        assert_eq!(driver.launch_count.load(Ordering::SeqCst), 1);
        assert_eq!(driver.load_count.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn test_cuda_kernel_launcher_launch_peer_hits_during_cold_load() {
        // A hit must progress in another context and on another stream of the same context.
        for separate_contexts in [true, false] {
            let driver = Arc::new(TestCudaDriver::default());
            driver.context_from_stream.store(separate_contexts, Ordering::SeqCst);
            let launcher = Arc::new(test_launcher(driver.clone(), 2));
            let warm = test_artifact(Vec::new());
            assert_eq!(unsafe { launcher.launch(&warm, &test_launch_on_stream(17)) }, Ok(()));

            let cold = test_artifact_with_bytes(test_cubin(100, &[2]), Vec::new());
            let (worker, resume) = start_blocked_launch(&launcher, &driver.load_gate, &cold, 16);
            let peer = unsafe { launcher.launch(&warm, &test_launch_on_stream(17)) };
            resume.send(()).unwrap();

            assert_eq!(peer, Ok(()));
            assert_eq!(worker.join().unwrap(), Ok(()));
            assert!(driver.synchronized_contexts.lock().unwrap().is_empty());
        }
    }

    #[test]
    fn test_cuda_kernel_launcher_launch_victim_needs_evidence_from_every_stream() {
        let driver = Arc::new(TestCudaDriver::default());
        driver.hold_submissions.store(true, Ordering::SeqCst);
        let launcher = test_launcher(driver.clone(), 2);
        let first = test_artifact(Vec::new());
        let second = test_artifact_with_bytes(test_cubin(100, &[2]), Vec::new());
        let third = test_artifact_with_bytes(test_cubin(100, &[3]), Vec::new());
        for (artifact, stream) in [(&first, 16), (&second, 17), (&first, 17), (&second, 16)] {
            assert_eq!(unsafe { launcher.launch(artifact, &test_launch_on_stream(stream)) }, Ok(()));
        }

        // Completing the last launches of the second module and the newer launch of the first leaves the first module's
        // initial stream outstanding.
        driver.outstanding.lock().unwrap().retain(|pair| *pair == (1, 16));
        assert_eq!(unsafe { launcher.launch(&third, &test_launch_on_stream(17)) }, Ok(()));
        assert_eq!(*driver.unloaded_modules.lock().unwrap(), [2]);
        assert!(driver.synchronized_contexts.lock().unwrap().is_empty());

        // This host thread must signal completion of the first module, so the miss cannot block.
        let miss = unsafe { launcher.launch(&second, &test_launch_on_stream(16)) };
        let expected = "CUDA kernel cache partition is full and all cached modules in that context/device are in use";
        assert!(matches!(miss, Err(Error::Unavailable { message, .. }) if message == expected));
        assert!(driver.synchronized_contexts.lock().unwrap().is_empty());
        driver.outstanding.lock().unwrap().remove(&(1, 16));
        assert_eq!(unsafe { launcher.launch(&second, &test_launch_on_stream(16)) }, Ok(()));
        assert_eq!(*driver.unloaded_modules.lock().unwrap(), [2, 1]);
    }

    #[test]
    fn test_cuda_kernel_launcher_launch_concurrent_load_waiters_share_one_result() {
        for fail in [false, true] {
            let driver = Arc::new(TestCudaDriver::default());
            let launcher = Arc::new(test_launcher(driver.clone(), 2));
            for suffix in [1, 2] {
                let victim = test_artifact_with_bytes(test_cubin(100, &[suffix]), Vec::new());
                assert_eq!(unsafe { launcher.launch(&victim, &test_launch()) }, Ok(()));
            }

            let requested = test_artifact_with_bytes(test_cubin(100, &[3]), Vec::new());
            driver.fail_after_module_load.store(fail, Ordering::SeqCst);
            let (first, resume) = start_blocked_launch(&launcher, &driver.load_gate, &requested, 16);
            let peer_launcher = launcher.clone();
            let peer_artifact = requested.clone();
            let second = std::thread::spawn(move || unsafe { peer_launcher.launch(&peer_artifact, &test_launch()) });
            wait_for_load_waiter(&launcher, &requested);
            resume.send(()).unwrap();

            let first_result = first.join().unwrap();
            assert_eq!(join_waiter(second), first_result);
            assert_eq!(driver.load_count.load(Ordering::SeqCst), 3);
            assert_eq!(launcher.cache_statistics().evictions(), 1);

            if fail {
                let expected = "injected CUDA symbol lookup failure";
                assert!(matches!(first_result, Err(Error::Internal { message, .. }) if message == expected));
                assert_eq!(cached_kernel_count(&launcher), 1);
                driver.fail_after_module_load.store(false, Ordering::SeqCst);
                assert_eq!(unsafe { launcher.launch(&requested, &test_launch()) }, Ok(()));
                assert_eq!(driver.load_count.load(Ordering::SeqCst), 4);
            } else {
                assert_eq!(first_result, Ok(()));
                assert_eq!(driver.launch_count.load(Ordering::SeqCst), 4);
            }
        }
    }

    #[test]
    fn test_cuda_kernel_launcher_launch_panic_during_load_releases_waiters() {
        let driver = Arc::new(TestCudaDriver::default());
        driver.panic_on_load.store(true, Ordering::SeqCst);
        let launcher = Arc::new(test_launcher(driver.clone(), 2));
        let artifact = test_artifact(Vec::new());

        let (loader, resume) = start_blocked_launch(&launcher, &driver.load_gate, &artifact, 16);
        let peer_launcher = launcher.clone();
        let peer_artifact = artifact.clone();
        let waiter = std::thread::spawn(move || unsafe { peer_launcher.launch(&peer_artifact, &test_launch()) });
        wait_for_load_waiter(&launcher, &artifact);
        resume.send(()).unwrap();

        assert!(loader.join().is_err());
        assert!(matches!(
            join_waiter(waiter),
            Err(Error::Internal { message, .. }) if message == "CUDA kernel load aborted unexpectedly",
        ));
        assert_eq!(cached_kernel_count(&launcher), 0);

        // Clearing the panic leaves the launcher usable without deadlocking on a poisoned mutex or stale loading slot.
        driver.panic_on_load.store(false, Ordering::SeqCst);
        assert_eq!(unsafe { launcher.launch(&artifact, &test_launch()) }, Ok(()));
        assert_eq!(cached_kernel_count(&launcher), 1);
    }

    #[test]
    fn test_cuda_kernel_launcher_launch_concurrent_misses_respect_limit() {
        let driver = Arc::new(TestCudaDriver::default());
        driver.hold_submissions.store(true, Ordering::SeqCst);
        let launcher = Arc::new(test_launcher(driver.clone(), 1));
        let first = test_artifact(Vec::new());

        let (loader, resume) = start_blocked_launch(&launcher, &driver.load_gate, &first, 16);
        let peer_launcher = launcher.clone();
        let peer = std::thread::spawn(move || {
            let second = test_artifact_with_bytes(test_cubin(100, &[2]), Vec::new());
            unsafe { peer_launcher.launch(&second, &test_launch_on_stream(17)) }
        });

        let limit = Instant::now() + Duration::from_secs(4);
        while launcher.kernels.lock().unwrap().values().next().unwrap().state.lock().unwrap().loading.len() != 2 {
            assert!(Instant::now() < limit, "peer failed to register its load");
            std::thread::yield_now();
        }

        resume.send(()).unwrap();
        assert_eq!(loader.join().unwrap(), Ok(()));
        let expected = "CUDA kernel cache partition is full and all cached modules in that context/device are in use";
        assert!(matches!(peer.join().unwrap(), Err(Error::Unavailable { message, .. }) if message == expected));
        assert_eq!(driver.load_count.load(Ordering::SeqCst), 1);
        assert_eq!(cached_kernel_count(&launcher), 1);

        driver.outstanding.lock().unwrap().clear();
    }

    #[test]
    fn test_cuda_kernel_launcher_launch_concurrent_partitions() {
        // Four artifacts launched from eight threads over three streams that resolve to distinct contexts and devices
        // must load each artifact once per partition and unload everything on drop without context synchronization.
        let driver = Arc::new(TestCudaDriver::default());
        driver.context_from_stream.store(true, Ordering::SeqCst);
        let launcher = Arc::new(test_launcher(driver.clone(), 8));
        let artifacts = Arc::new(
            (0u8..4)
                .map(|index| test_artifact_with_bytes(test_cubin(100, &[index]), Vec::new()))
                .collect::<Vec<_>>(),
        );
        let streams = [16usize, 17, 18];

        let threads = (0..8)
            .map(|thread| {
                let launcher = launcher.clone();
                let artifacts = artifacts.clone();
                std::thread::spawn(move || {
                    for round in 0..4 {
                        for (index, artifact) in artifacts.iter().enumerate() {
                            let launch = test_launch_on_stream(streams[(thread + round + index) % streams.len()]);
                            assert_eq!(unsafe { launcher.launch(artifact, &launch) }, Ok(()));
                        }
                    }
                })
            })
            .collect::<Vec<_>>();

        for thread in threads {
            thread.join().unwrap();
        }

        assert_eq!(driver.load_count.load(Ordering::SeqCst), artifacts.len() * streams.len());
        assert_eq!(driver.launch_count.load(Ordering::SeqCst), 8 * 4 * artifacts.len());
        assert_eq!(cached_kernel_count(&launcher), artifacts.len() * streams.len());

        let statistics = launcher.cache_statistics();
        assert_eq!(statistics.misses(), (artifacts.len() * streams.len()) as u64);
        assert_eq!(statistics.hits() + statistics.misses(), (8 * 4 * artifacts.len()) as u64);
        assert_eq!(statistics.evictions(), 0);

        drop(launcher);
        assert_eq!(driver.unload_count.load(Ordering::SeqCst), artifacts.len() * streams.len());
        assert!(driver.synchronized_contexts.lock().unwrap().is_empty());
    }

    #[test]
    fn test_cuda_kernel_launcher_launch_capture_rejected_before_cache_mutation() {
        let driver = Arc::new(TestCudaDriver::default());
        let launcher = test_launcher(driver.clone(), 1);
        let first = test_artifact(Vec::new());
        let second = test_artifact_with_bytes(test_cubin(100, &[4]), Vec::new());
        assert_eq!(unsafe { launcher.launch(&first, &test_launch()) }, Ok(()));

        driver.stream_is_capturing.store(true, Ordering::SeqCst);
        assert!(matches!(
            unsafe { launcher.launch(&first, &test_launch()) },
            Err(Error::Unavailable { message, .. })
                if message == "CUDA kernel launches on capturing streams are unsupported",
        ));
        assert!(matches!(
            unsafe { launcher.launch(&second, &test_launch()) },
            Err(Error::Unavailable { message, .. })
                if message == "CUDA kernel launches on capturing streams are unsupported",
        ));

        assert_eq!(
            launcher.cache_statistics(),
            CudaKernelCacheStatistics { hits: 0, misses: 1, evictions: 0, uncertain_unloads: 0 },
        );
        assert_eq!(driver.load_count.load(Ordering::SeqCst), 1);
        assert_eq!(driver.launch_count.load(Ordering::SeqCst), 1);
        assert_eq!(driver.unload_count.load(Ordering::SeqCst), 0);
        driver.stream_is_capturing.store(false, Ordering::SeqCst);
    }

    #[test]
    fn test_cuda_kernel_launcher_launch_reuses_module_with_different_dimensions() {
        let driver = Arc::new(TestCudaDriver::default());
        let launcher = test_launcher(driver.clone(), 2);
        let artifact = test_artifact(Vec::new());
        assert_eq!(unsafe { launcher.launch(&artifact, &test_launch()) }, Ok(()));

        let same_shared_memory = CudaKernelLaunchDimensions::new([7, 8, 9], [10, 2, 3], 128).unwrap();
        let grid_variant = artifact.with_launch_dimensions(same_shared_memory);
        assert_eq!(unsafe { launcher.launch(&grid_variant, &test_launch_on_stream(17)) }, Ok(()));
        assert_eq!(*driver.recorded_launch.lock().unwrap(), Some((same_shared_memory, 17)));
        assert_eq!(driver.load_count.load(Ordering::SeqCst), 1);
        assert_eq!(launcher.cache_statistics().hits(), 1);

        let larger_shared_memory = CudaKernelLaunchDimensions::new([7, 8, 9], [10, 2, 3], 65_536).unwrap();
        let shared_memory_variant = artifact.with_launch_dimensions(larger_shared_memory);
        assert_eq!(unsafe { launcher.launch(&shared_memory_variant, &test_launch_on_stream(17)) }, Ok(()));
        assert_eq!(*driver.recorded_launch.lock().unwrap(), Some((larger_shared_memory, 17)));
        assert_eq!(driver.load_count.load(Ordering::SeqCst), 2);
        assert_eq!(launcher.cache_statistics().misses(), 2);
    }

    #[test]
    fn test_cuda_kernel_launcher_launch_checks_cluster() {
        let driver = Arc::new(TestCudaDriver::default());
        *driver.required_cluster.lock().unwrap() = Some([1, 2, 1]);
        let launcher = test_launcher(driver.clone(), 2);
        let artifact = test_artifact(Vec::new());
        let mismatched = artifact.clone().with_cluster([1; 3]).unwrap();
        let matching = artifact.clone().with_cluster([1, 2, 1]).unwrap();
        let dimensions = CudaKernelLaunchDimensions::new([1, 3, 1], [1; 3], 128).unwrap();

        // The variants share one module, so the checks must cover the first load and every later cache hit.
        for _ in 0..2 {
            assert!(matches!(
                unsafe { launcher.launch(&mismatched, &test_launch()) },
                Err(Error::InvalidArgument { message, .. })
                    if message ==
                        "CUDA kernel `test_kernel` declares a cluster of [1, 1, 1] blocks, but its loaded function \
                         requires [1, 2, 1]",
            ));
            assert!(matches!(
                unsafe { launcher.launch(&matching.with_launch_dimensions(dimensions), &test_launch()) },
                Err(Error::InvalidArgument { message, .. })
                    if message ==
                        "CUDA kernel `test_kernel` declares a cluster of [1, 2, 1] blocks, which does not divide its \
                         grid [1, 3, 1]",
            ));
        }
        assert_eq!(driver.launch_count.load(Ordering::SeqCst), 0);

        // Without a declaration the grid may count clusters, so the driver decides.
        assert_eq!(unsafe { launcher.launch(&matching, &test_launch()) }, Ok(()));
        assert_eq!(unsafe { launcher.launch(&artifact.with_launch_dimensions(dimensions), &test_launch()) }, Ok(()));
        assert_eq!(driver.load_count.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn test_cuda_kernel_launcher_launch_failure() {
        let driver = Arc::new(TestCudaDriver::default());
        driver.fail_launch.store(true, Ordering::SeqCst);
        let launcher = test_launcher(driver.clone(), 2);
        let artifact = test_artifact(Vec::new());

        assert!(matches!(
            unsafe { launcher.launch(&artifact, &test_launch()) },
            Err(Error::Internal { message, .. }) if message == "injected CUDA kernel launch failure",
        ));
        assert_eq!(cached_kernel_count(&launcher), 1);
        assert_eq!(driver.launch_count.load(Ordering::SeqCst), 0);

        driver.fail_launch.store(false, Ordering::SeqCst);
        assert_eq!(unsafe { launcher.launch(&artifact, &test_launch()) }, Ok(()));
        assert_eq!(driver.load_count.load(Ordering::SeqCst), 1);
        assert_eq!(driver.launch_count.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn test_cuda_kernel_launcher_launch_uncertain_eviction() {
        let driver = Arc::new(TestCudaDriver::default());
        let launcher = test_launcher(driver.clone(), 1);
        let first = test_artifact(Vec::new());
        let second = test_artifact_with_bytes(test_cubin(100, &[4]), Vec::new());
        assert_eq!(unsafe { launcher.launch(&first, &test_launch()) }, Ok(()));

        driver.fail_unload.store(true, Ordering::SeqCst);
        let miss = unsafe { launcher.launch(&second, &test_launch()) };
        let expected = "injected CUDA module 1 unload failure";
        assert!(matches!(miss, Err(Error::Internal { message, .. }) if message == expected));
        assert_eq!(cached_kernel_count(&launcher), 0);
        assert_eq!(launcher.cache_statistics().evictions(), 0);
        assert_eq!(launcher.cache_statistics().uncertain_unloads(), 1);

        driver.fail_unload.store(false, Ordering::SeqCst);
        assert_eq!(unsafe { launcher.launch(&second, &test_launch()) }, Ok(()));
        drop(launcher);
        assert_eq!(*driver.unloaded_modules.lock().unwrap(), vec![1, 2]);
    }

    #[test]
    fn test_cuda_kernel_launcher_launch_all_entries_borrowed() {
        let driver = Arc::new(TestCudaDriver::default());
        let launcher = Arc::new(test_launcher(driver.clone(), 1));
        let first = test_artifact(Vec::new());
        let second = test_artifact_with_bytes(test_cubin(100, &[4]), Vec::new());

        let (thread, resume) = start_blocked_launch(&launcher, &driver.launch_gate, &first, 16);
        let result = unsafe { launcher.launch(&second, &test_launch()) };
        resume.send(()).unwrap();

        assert_eq!(thread.join().unwrap(), Ok(()));
        assert!(matches!(
            result,
            Err(Error::Unavailable { message, .. })
                if message
                    == "CUDA kernel cache partition is full and all cached modules in that context/device are in use",
        ));
        assert_eq!(driver.unload_count.load(Ordering::SeqCst), 0);
        assert_eq!(unsafe { launcher.launch(&second, &test_launch()) }, Ok(()));
        assert_eq!(*driver.unloaded_modules.lock().unwrap(), vec![1]);
    }

    #[test]
    fn test_cuda_kernel_launcher_launch_evicts_idle_entry_while_another_is_borrowed() {
        let driver = Arc::new(TestCudaDriver::default());
        let launcher = Arc::new(test_launcher(driver.clone(), 2));
        let first = test_artifact(Vec::new());
        let second = test_artifact_with_bytes(test_cubin(100, &[4]), Vec::new());
        let third = test_artifact_with_bytes(test_cubin(100, &[5]), Vec::new());
        assert_eq!(unsafe { launcher.launch(&first, &test_launch()) }, Ok(()));
        assert_eq!(unsafe { launcher.launch(&second, &test_launch()) }, Ok(()));
        let (thread, resume) = start_blocked_launch(&launcher, &driver.launch_gate, &first, 16);

        // Touch the idle module last so the older active module cannot be selected for eviction.
        let second_result = unsafe { launcher.launch(&second, &test_launch()) };
        let third_result = unsafe { launcher.launch(&third, &test_launch()) };
        resume.send(()).unwrap();
        assert_eq!(thread.join().unwrap(), Ok(()));
        assert_eq!(second_result, Ok(()));
        assert_eq!(third_result, Ok(()));
        assert_eq!(*driver.unloaded_modules.lock().unwrap(), vec![2]);
        assert_eq!(launcher.cache_statistics().evictions(), 1);
    }

    #[test]
    fn test_cuda_kernel_launcher_launch_hit_during_idle_query() {
        let driver = Arc::new(TestCudaDriver::default());
        let launcher = Arc::new(test_launcher(driver.clone(), 1));
        let first = test_artifact(Vec::new());
        let second = test_artifact_with_bytes(test_cubin(100, &[4]), Vec::new());
        assert_eq!(unsafe { launcher.launch(&first, &test_launch()) }, Ok(()));
        let (miss, resume) = start_blocked_launch(&launcher, &driver.idle_gate, &second, 16);

        // The miss has already observed an idle module. Complete a host submission before the query returns so its
        // borrow is gone but the new device work still needs the module.
        driver.hold_submissions.store(true, Ordering::SeqCst);
        assert_eq!(unsafe { launcher.launch(&first, &test_launch_on_stream(17)) }, Ok(()));
        resume.send(()).unwrap();
        let expected = "CUDA kernel cache partition is full and all cached modules in that context/device are in use";
        assert!(matches!(miss.join().unwrap(), Err(Error::Unavailable { message, .. }) if message == expected));
        assert_eq!(driver.unload_count.load(Ordering::SeqCst), 0);

        driver.outstanding.lock().unwrap().clear();
        assert_eq!(unsafe { launcher.launch(&second, &test_launch()) }, Ok(()));
        assert_eq!(*driver.unloaded_modules.lock().unwrap(), [1]);
    }

    #[test]
    fn test_cuda_kernel_launcher_launch_least_recently_used_eviction() {
        let driver = Arc::new(TestCudaDriver::default());
        let launcher = test_launcher(driver.clone(), 2);
        let first = test_artifact(Vec::new());
        let second = test_artifact_with_bytes(test_cubin(100, &[4]), Vec::new());
        let third = test_artifact_with_bytes(test_cubin(100, &[5]), Vec::new());

        assert_eq!(unsafe { launcher.launch(&first, &test_launch()) }, Ok(()));
        assert_eq!(unsafe { launcher.launch(&second, &test_launch()) }, Ok(()));
        assert_eq!(unsafe { launcher.launch(&first, &test_launch()) }, Ok(()));
        assert_eq!(unsafe { launcher.launch(&third, &test_launch()) }, Ok(()));
        assert_eq!(*driver.unloaded_modules.lock().unwrap(), vec![2]);
        assert_eq!(unsafe { launcher.launch(&first, &test_launch()) }, Ok(()));
        assert_eq!(driver.load_count.load(Ordering::SeqCst), 3);
        assert_eq!(launcher.cache_statistics().evictions(), 1);
    }

    #[test]
    fn test_cuda_kernel_launcher_launch_gpu_ptx() {
        let Some(context) = TestContext::new() else { return };
        let mut launcher = CudaKernelLauncher::new(CudaVersion::CUDA_12_0).unwrap();
        let artifact = test_ptx(false);

        assert_eq!(unsafe { launcher.launch(&artifact, &context.launch(41)) }, Ok(()));
        assert_eq!(context.read(), 42);
        assert_eq!(unsafe { launcher.launch(&artifact, &context.launch(99)) }, Ok(()));
        assert_eq!(context.read(), 100);
        assert_eq!(launcher.cache_statistics().misses(), 1);
        assert_eq!(launcher.cache_statistics().hits(), 1);
        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
    }

    #[test]
    fn test_cuda_kernel_launcher_launch_gpu_shared_memory() {
        let Some(context) = TestContext::new() else { return };
        let mut launcher = CudaKernelLauncher::new(CudaVersion::CUDA_12_0).unwrap();
        let artifact = test_ptx(true);
        assert_eq!(unsafe { launcher.launch(&artifact, &context.launch(41)) }, Ok(()));
        assert_eq!(context.read(), 42);

        let grid_variant =
            artifact.with_launch_dimensions(CudaKernelLaunchDimensions::new([2, 1, 1], [1; 3], 65_536).unwrap());
        assert_eq!(unsafe { launcher.launch(&grid_variant, &context.launch(45)) }, Ok(()));
        assert_eq!(context.read(), 47);
        assert_eq!(launcher.cache_statistics().hits(), 1);

        let larger = artifact.with_launch_dimensions(CudaKernelLaunchDimensions::new([1; 3], [1; 3], 66_560).unwrap());
        assert_eq!(unsafe { launcher.launch(&larger, &context.launch(51)) }, Ok(()));
        assert_eq!(context.read(), 52);
        assert_eq!(launcher.cache_statistics().misses(), 2);
        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
    }

    #[test]
    fn test_cuda_kernel_launcher_launch_gpu_local_memory() {
        let Some(context) = TestContext::new() else { return };
        let mut launcher = CudaKernelLauncher::new(CudaVersion::CUDA_12_0).unwrap();

        // The offsets depend on the launch, so the driver cannot remove the array.
        let artifact = |bytes: u32| {
            let body = formatdoc! {"
                .local .align 8 .b8 depot[{bytes}];
                .reg .u64 base, stored, loaded;
                .reg .u32 offset;
                mov.u64 base, depot;
                cvt.u64.u32 stored, value;
                add.u64 stored, stored, base;
                mov.u32 offset, %nctaid.x;
                mul.lo.u32 offset, offset, 40;
                cvt.u64.u32 loaded, offset;
                add.u64 loaded, loaded, base;
                st.local.u32 [stored], value;
                ld.local.u32 value, [loaded];
            "};
            test_ptx_with_body(&body, 0)
        };

        assert_eq!(unsafe { launcher.launch(&artifact(262_144), &context.launch(40)) }, Ok(()));
        assert_eq!(context.read(), 41);

        // The driver loads this kernel but would reject its launch without naming the resource.
        assert!(matches!(
            unsafe { launcher.launch(&artifact(524_296), &context.launch(40)) },
            Err(Error::InvalidArgument { message, .. })
                if message.starts_with("CUDA kernel `add_grid_width` requires 524296 bytes of local memory per thread"),
        ));
        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
    }

    #[test]
    #[ignore = "requires a CUDA device with compute capability 9.0 or newer"]
    fn test_cuda_kernel_launcher_launch_gpu_tensor_map() {
        let context = TestContext::new().unwrap();
        let mut launcher = CudaKernelLauncher::new(CudaVersion::CUDA_12_0).unwrap();

        // Copies the tile that starts at row 1 and column 4 to shared memory and weights its elements by position.
        let source = indoc! {"
            .version 8.0
            .target sm_90
            .address_size 64
            .visible .entry sum_tile(.param .align 64 .b8 map[128], .param .u64 output) {
                .shared .align 128 .b8 tile[64];
                .shared .align 8 .b8 barrier[8];
                .reg .u64 descriptor, address, state;
                .reg .u32 value, weight, sum, cursor;
                .reg .b32 row, column;
                .reg .pred ready, more;
                mov.b64 descriptor, map;
                cvta.param.u64 descriptor, descriptor;
                mbarrier.init.shared::cta.b64 [barrier], 1;
                fence.proxy.async.shared::cta;
                mbarrier.arrive.expect_tx.shared::cta.b64 state, [barrier], 64;
                mov.u32 row, 1;
                mov.u32 column, 4;
                cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes
                    [tile], [descriptor, {column, row}], [barrier];
            wait:
                mbarrier.try_wait.parity.shared::cta.b64 ready, [barrier], 0;
                @!ready bra wait;
                mov.u32 sum, 0;
                mov.u32 weight, 1;
                mov.u32 cursor, tile;
            next:
                ld.shared.u32 value, [cursor];
                mad.lo.u32 sum, value, weight, sum;
                add.u32 cursor, cursor, 4;
                add.u32 weight, weight, 1;
                setp.le.u32 more, weight, 16;
                @more bra next;
                ld.param.u64 address, [output];
                st.global.u32 [address], sum;
                ret;
            }
        "};
        let artifact = test_ptx_with_blocks(
            source,
            "sum_tile",
            1,
            [CudaKernelParameterType::TensorMap, CudaKernelParameterType::DevicePointer],
        );
        let expected = |values: &[u32; 64]| -> u32 {
            (0..16)
                .map(|index| (index + 1) * values[(1 + index as usize / 4) * 8 + 4 + index as usize % 4])
                .sum()
        };

        let first = std::array::from_fn(|index| index as u32);
        let matrix = context.allocate(&first);
        let layout = CudaTensorMapLayout::new(CudaScalarType::U32, [8, 8], [32], [4, 4]);

        // The graph copies the descriptor and owns its module, so neither the frame nor the launcher has to stay alive.
        let mut graph = {
            let map = launcher.encode_tensor_map(matrix, &layout).unwrap();
            let launch = CudaKernelLaunch::new(context.stream(), [map.into(), context.output().into()]);
            assert_eq!(unsafe { launcher.launch(&artifact, &launch) }, Ok(()));
            assert_eq!(context.read(), expected(&first));
            unsafe { CudaKernelGraph::capture(CudaVersion::CUDA_12_0, &[(&artifact, &launch)]) }.unwrap()
        };
        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));

        for step in 1..3 {
            let values = std::array::from_fn(|index| step * 1_000 + index as u32);
            context.write(matrix, &values);
            assert_eq!(unsafe { graph.launch() }, Ok(()));
            assert_eq!(context.read(), expected(&values));
        }

        // The descriptor contains an address of the captured context, so another context cannot replay the graph.
        let other = TestContext::new().unwrap();
        assert!(matches!(
            unsafe { graph.launch() },
            Err(Error::InvalidArgument { message, .. })
                if message == "the CUDA stream does not belong to the current CUDA context",
        ));
        drop(other);
        assert_eq!(unsafe { graph.launch() }, Ok(()));
        assert_eq!(graph.shutdown(), Ok(()));
    }

    #[test]
    #[ignore = "requires a CUDA device with compute capability 9.0 or newer"]
    fn test_cuda_kernel_launcher_launch_gpu_cluster() {
        let context = TestContext::new().unwrap();
        let mut launcher = CudaKernelLauncher::new(CudaVersion::CUDA_12_0).unwrap();

        // Each block publishes a word in its shared memory and stores the word of the other block in its cluster.
        let source = indoc! {"
            .version 8.0
            .target sm_90
            .address_size 64
            .visible .entry read_peer(.param .u64 output, .param .u32 input)
            .reqnctapercluster 2 {
                .shared .align 4 .b8 word[4];
                .reg .u64 address, peer;
                .reg .u32 value, rank, offset;
                ld.param.u32 value, [input];
                mov.u32 rank, %cluster_ctarank;
                mad.lo.u32 value, value, 10, rank;
                st.shared.u32 [word], value;
                barrier.cluster.arrive.release.aligned;
                barrier.cluster.wait.acquire.aligned;
                xor.b32 offset, rank, 1;
                mov.u64 peer, word;
                mapa.shared::cluster.u64 peer, peer, offset;
                ld.shared::cluster.u32 value, [peer];
                ld.param.u64 address, [output];
                mul.wide.u32 peer, rank, 4;
                add.u64 address, address, peer;
                st.global.u32 [address], value;
                barrier.cluster.arrive.release.aligned;
                barrier.cluster.wait.acquire.aligned;
                ret;
            }
        "};
        let parameters = [CudaKernelParameterType::DevicePointer, CudaKernelParameterType::Scalar(CudaScalarType::U32)];
        let artifact = test_ptx_with_blocks(source, "read_peer", 2, parameters).with_cluster([2, 1, 1]).unwrap();
        let output = context.allocate(&[0; 2]);
        let launch = CudaKernelLaunch::new(context.stream(), [output.into(), 4u32.into()]);

        // Neither mismatch enqueues the kernel, whether it finds the module on a miss or on a hit.
        let mismatched = artifact.clone().with_cluster([1; 3]).unwrap();
        assert!(matches!(
            unsafe { launcher.launch(&mismatched, &launch) },
            Err(Error::InvalidArgument { message, .. })
                if message ==
                    "CUDA kernel `read_peer` declares a cluster of [1, 1, 1] blocks, but its loaded function requires \
                     [2, 1, 1]",
        ));
        let indivisible = artifact.with_launch_dimensions(CudaKernelLaunchDimensions::from_1d(3, 1).unwrap());
        assert!(matches!(
            unsafe { launcher.launch(&indivisible, &launch) },
            Err(Error::InvalidArgument { message, .. })
                if message ==
                    "CUDA kernel `read_peer` declares a cluster of [2, 1, 1] blocks, which does not divide its grid \
                     [3, 1, 1]",
        ));
        assert_eq!(context.read_array(output), [0; 2]);

        let resources = unsafe { launcher.resources(&artifact, context.stream()) }.unwrap();
        assert_eq!(resources.required_cluster(), Some([2, 1, 1]));
        assert_eq!(resources.local_memory_bytes(), 0);
        assert_eq!(resources.maximum_threads_per_block(), 1_024);
        assert!(resources.registers_per_thread() > 0);
        assert!(resources.static_shared_memory_bytes() >= 4);

        assert_eq!(unsafe { launcher.launch(&artifact, &launch) }, Ok(()));
        assert_eq!(context.read_array(output), [41, 40]);

        let mut graph = unsafe { CudaKernelGraph::capture(CudaVersion::CUDA_12_0, &[(&artifact, &launch)]) }.unwrap();
        assert_eq!(unsafe { launcher.clear() }, Ok(()));
        for _ in 0..2 {
            context.write(output, &[0; 2]);
            assert_eq!(unsafe { graph.launch() }, Ok(()));
            assert_eq!(context.read_array(output), [41, 40]);
        }
        assert_eq!(graph.shutdown(), Ok(()));
        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
    }

    #[test]
    #[ignore = "requires a CUDA 13 driver and a device with compute capability 9.0 or newer"]
    fn test_cuda_kernel_launcher_launch_gpu_cluster_directives() {
        let context = TestContext::new().unwrap();
        let mut launcher = CudaKernelLauncher::new(CudaVersion::CUDA_12_0).unwrap();

        // Counts the blocks that ran and records how many of them each cluster has.
        let artifact = |directives: &str| {
            let source = formatdoc! {"
                .version 9.0
                .target sm_90
                .address_size 64
                .visible .entry count_blocks(.param .u64 output) {directives} {{
                    .reg .u64 address;
                    .reg .u32 count, size;
                    ld.param.u64 address, [output];
                    atom.global.add.u32 count, [address], 1;
                    mov.u32 size, %cluster_nctaid.x;
                    st.global.u32 [address+4], size;
                    ret;
                }}
            "};
            test_ptx_with_blocks(&source, "count_blocks", 3, [CudaKernelParameterType::DevicePointer])
        };
        let output = context.allocate(&[0; 2]);
        let launch = CudaKernelLaunch::new(context.stream(), [output.into()]);

        // This grid counts clusters, so it does not have to be a multiple of their size.
        let clusters = artifact(".reqntid 1 .reqnctapercluster 2 .blocksareclusters");
        assert_eq!(unsafe { launcher.launch(&clusters, &launch) }, Ok(()));
        assert_eq!(context.read_array(output), [6, 2]);
        let mut graph = unsafe { CudaKernelGraph::capture(CudaVersion::CUDA_12_0, &[(&clusters, &launch)]) }.unwrap();
        assert_eq!(unsafe { graph.launch() }, Ok(()));
        assert_eq!(context.read_array(output), [12, 2]);
        assert_eq!(graph.shutdown(), Ok(()));

        // CUDA fails every launch of this kernel, while a captured graph would run it without clusters.
        let unspecified = artifact(".explicitcluster");
        for result in [
            unsafe { launcher.launch(&unspecified, &launch) },
            unsafe { CudaKernelGraph::capture(CudaVersion::CUDA_12_0, &[(&unspecified, &launch)]) }.map(|_| ()),
        ] {
            assert!(matches!(
                result,
                Err(Error::InvalidArgument { message, .. })
                    if message ==
                        "CUDA kernel `count_blocks` must run in clusters but does not fix their shape. Set it with \
                         the PTX directive `.reqnctapercluster`",
            ));
        }
        assert_eq!(context.read_array(output), [12, 2]);
        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
    }

    #[test]
    #[ignore = "requires a CUDA device with compute capability 10.0 or newer"]
    fn test_cuda_kernel_launcher_launch_gpu_cluster_launch_control() {
        let context = TestContext::new().unwrap();
        let mut launcher = CudaKernelLauncher::new(CudaVersion::CUDA_12_0).unwrap();

        // The first block of each running cluster adds the one-based indices of both of its blocks to the first word
        // of the output. It then claims further clusters until none remain. The second word counts running clusters.
        let source = indoc! {"
            .version 8.6
            .target sm_100
            .address_size 64
            .visible .entry claim_clusters(.param .u64 output)
            .reqnctapercluster 2 {
                .shared .align 16 .b8 response[16];
                .shared .align 8 .b8 barrier[8];
                .reg .b128 handle;
                .reg .u64 address, state;
                .reg .u32 rank, block, count, parity;
                .reg .pred skip, ready, claimed;
                mov.u32 rank, %cluster_ctarank;
                setp.ne.u32 skip, rank, 0;
                @skip ret;
                ld.param.u64 address, [output];
                atom.global.add.u32 count, [address+4], 1;
                mbarrier.init.shared::cta.b64 [barrier], 1;
                mov.u32 block, %ctaid.x;
                mov.u32 parity, 0;
            next:
                fence.proxy.async.shared::cta;
                mbarrier.arrive.expect_tx.shared::cta.b64 state, [barrier], 16;
                clusterlaunchcontrol.try_cancel.async.mbarrier::complete_tx::bytes.shared::cta.b128
                    [response], [barrier];
                mad.lo.u32 count, block, 2, 3;
                atom.global.add.u32 count, [address], count;
            wait:
                mbarrier.try_wait.parity.shared::cta.b64 ready, [barrier], parity;
                @!ready bra wait;
                xor.b32 parity, parity, 1;
                ld.shared.b128 handle, [response];
                clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 claimed, handle;
                @!claimed ret;
                clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 {block, count, count, count}, handle;
                bra next;
            }
        "};
        let blocks = 8_192;
        let artifact = test_ptx_with_blocks(source, "claim_clusters", blocks, [CudaKernelParameterType::DevicePointer])
            .with_cluster([2, 1, 1])
            .unwrap();

        // Large shared memory limits how many clusters run at once, which leaves most of the grid to be claimed.
        let artifact =
            artifact.with_launch_dimensions(artifact.launch_dimensions().with_dynamic_shared_memory_bytes(200_000));
        let total = blocks * (blocks + 1) / 2;
        let output = context.allocate(&[0; 2]);
        let launch = CudaKernelLaunch::new(context.stream(), [output.into()]);
        assert_eq!(unsafe { launcher.launch(&artifact, &launch) }, Ok(()));
        let [sum, running] = context.read_array(output);
        assert_eq!(sum, total);
        assert!((1..blocks / 2).contains(&running), "{running}");

        // Every replay has to cover the complete grid again.
        let mut graph = unsafe { CudaKernelGraph::capture(CudaVersion::CUDA_12_0, &[(&artifact, &launch)]) }.unwrap();
        context.write(output, &[0; 2]);
        assert_eq!(unsafe { graph.launch() }, Ok(()));
        assert_eq!(unsafe { graph.launch() }, Ok(()));
        let [sum, running] = context.read_array(output);
        assert_eq!(sum, 2 * total);
        assert!((2..blocks).contains(&running), "{running}");
        assert_eq!(graph.shutdown(), Ok(()));
        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
    }

    #[test]
    fn test_cuda_kernel_launcher_launch_gpu_cubin() {
        let Some(context) = TestContext::new() else { return };
        let compiler = std::env::var_os("CUDA_NVCC").unwrap_or_else(|| "/usr/local/cuda/bin/nvcc".into());
        match Command::new(&compiler).arg("--version").output() {
            Ok(result) => assert!(result.status.success(), "nvcc version query failed"),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound && std::env::var_os("CUDA_NVCC").is_none() => {
                eprintln!("skipping cubin execution test because `nvcc` is unavailable (`CUDA_NVCC` is unset)");
                return;
            }
            Err(error) => panic!("failed to run nvcc ({error})"),
        }

        // The major architecture's base cubin also tests forward minor compatibility on newer minor revisions.
        let architecture = context.capability() / 10 * 10;
        let directory = tempfile::tempdir().unwrap();
        let image = directory.path().join("add_one.cubin");
        let source = directory.path().join("add_one.cu");
        std::fs::write(
            &source,
            indoc! {r#"
                // Independently compiled kernel for validating cubin loading
                // and forward minor compatibility on real GPUs.
                extern "C" __global__ void add_one(unsigned int* output, unsigned int input) {
                    *output = input + 1;
                }
            "#},
        )
        .unwrap();

        let result = Command::new(compiler)
            .arg("--cubin")
            .arg(format!("-arch=sm_{architecture}"))
            .arg(&source)
            .arg("-o")
            .arg(&image)
            .output()
            .expect("failed to execute nvcc");
        assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));

        let bytes = std::fs::read(&image).unwrap();
        let artifact = CudaKernelArtifact::new(
            CudaArtifactFormat::Cubin,
            bytes,
            "add_one",
            format!("sm_{architecture}"),
            CudaKernelLaunchDimensions::new([1; 3], [1; 3], 0).unwrap(),
            test_abi(),
        )
        .unwrap();
        assert_eq!(artifact.cubin_architecture(), Some(architecture));

        let mut launcher = CudaKernelLauncher::new(CudaVersion::CUDA_12_0).unwrap();
        assert_eq!(unsafe { launcher.launch(&artifact, &context.launch(41)) }, Ok(()));
        assert_eq!(context.read(), 42);
        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
    }

    #[test]
    fn test_cuda_kernel_launcher_launch_gpu_capture_rejection() {
        let Some(context) = TestContext::new() else { return };
        let mut launcher = CudaKernelLauncher::with_cache_limits(
            CudaVersion::CUDA_12_0,
            CudaKernelCacheLimits::new(1, DEFAULT_KERNEL_CACHE_ARTIFACT_BYTES_PER_CONTEXT_DEVICE).unwrap(),
        )
        .unwrap();
        let artifact = test_ptx(false);
        assert_eq!(unsafe { launcher.launch(&artifact, &context.launch(41)) }, Ok(()));
        assert_eq!(context.read(), 42);

        unsafe {
            let begin =
                load::<unsafe extern "C" fn(*mut c_void, i32) -> i32>(&context.library, c"cuStreamBeginCapture_v2");
            let status =
                load::<unsafe extern "C" fn(*mut c_void, *mut i32) -> i32>(&context.library, c"cuStreamIsCapturing");
            let end = load::<unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32>(
                &context.library,
                c"cuStreamEndCapture",
            );
            let destroy = load::<unsafe extern "C" fn(*mut c_void) -> i32>(&context.library, c"cuGraphDestroy");

            // This miss would evict the first module if capture were not checked before cache mutation.
            let second = test_ptx(true);
            let launch = context.launch(41);
            assert_eq!(begin(context.stream, ffi::STREAM_CAPTURE_MODE_THREAD_LOCAL), 0);
            let result = launcher.launch(&second, &launch);
            let mut capture_status = 0;
            let status_result = status(context.stream, &mut capture_status);

            // End capture before asserting so an assertion failure does not leave fixture cleanup inside capture.
            let mut graph = std::ptr::null_mut();
            assert_eq!(end(context.stream, &mut graph), 0);
            assert_eq!(destroy(graph), 0);
            assert!(matches!(
                result,
                Err(Error::Unavailable { message, .. })
                    if message == "CUDA kernel launches on capturing streams are unsupported",
            ));

            assert_eq!(status_result, 0);
            assert_eq!(capture_status, 1);
        }
        assert_eq!(launcher.cache_statistics().evictions(), 0);
        assert_eq!(unsafe { launcher.launch(&artifact, &context.launch(1)) }, Ok(()));
        assert_eq!(context.read(), 2);
        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
    }

    #[test]
    fn test_cuda_kernel_launcher_clear() {
        let driver = Arc::new(TestCudaDriver::default());
        let mut launcher = test_launcher(driver.clone(), 4);
        let first = test_artifact(Vec::new());
        let second = test_artifact_with_bytes(test_cubin(100, &[4]), Vec::new());
        let launch = test_launch();

        // Clearing idle modules skips context-wide synchronization.
        assert_eq!(unsafe { launcher.launch(&first, &launch) }, Ok(()));
        assert_eq!(unsafe { launcher.launch(&second, &launch) }, Ok(()));
        assert_eq!(unsafe { launcher.clear() }, Ok(()));
        assert_eq!(cached_kernel_count(&launcher), 0);
        assert_eq!(driver.unload_count.load(Ordering::SeqCst), 2);
        assert!(driver.synchronized_contexts.lock().unwrap().is_empty());

        // Clearing busy modules in one partition synchronizes that context once before unloading both modules.
        driver.hold_submissions.store(true, Ordering::SeqCst);
        assert_eq!(unsafe { launcher.launch(&first, &launch) }, Ok(()));
        assert_eq!(unsafe { launcher.launch(&second, &launch) }, Ok(()));
        assert_eq!(unsafe { launcher.clear() }, Ok(()));
        assert_eq!(cached_kernel_count(&launcher), 0);
        assert_eq!(*driver.synchronized_contexts.lock().unwrap(), vec![1]);
        assert_eq!(driver.unload_count.load(Ordering::SeqCst), 4);
    }

    #[test]
    fn test_cuda_kernel_launcher_clear_retains_failures_and_continues_other_contexts() {
        let driver = Arc::new(TestCudaDriver::default());
        let mut launcher = test_launcher(driver.clone(), 2);
        let artifact = test_artifact(Vec::new());
        assert_eq!(unsafe { launcher.launch(&artifact, &test_launch()) }, Ok(()));
        driver.context_id.store(2, Ordering::SeqCst);
        assert_eq!(unsafe { launcher.launch(&artifact, &test_launch()) }, Ok(()));

        driver.fail_unload_context.store(1, Ordering::SeqCst);
        assert!(matches!(
            unsafe { launcher.clear() },
            Err(Error::Internal { message, .. }) if message == "injected CUDA context activation failure",
        ));
        assert_eq!(cached_kernel_count(&launcher), 1);
        let mut attempted_contexts = driver.unload_contexts.lock().unwrap().clone();
        attempted_contexts.sort();
        assert_eq!(attempted_contexts, vec![1, 2]);

        driver.fail_unload_context.store(0, Ordering::SeqCst);
        assert_eq!(unsafe { launcher.clear() }, Ok(()));
        assert_eq!(cached_kernel_count(&launcher), 0);
        assert_eq!(driver.unload_count.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn test_cuda_kernel_launcher_clear_context() {
        let driver = Arc::new(TestCudaDriver::default());
        let mut launcher = test_launcher(driver.clone(), 2);
        let artifact = test_artifact(Vec::new());
        assert_eq!(unsafe { launcher.launch(&artifact, &test_launch()) }, Ok(()));
        driver.context_id.store(2, Ordering::SeqCst);
        assert_eq!(unsafe { launcher.launch(&artifact, &test_launch()) }, Ok(()));

        let stream = test_stream(16);
        assert_eq!(unsafe { launcher.clear_context(stream) }, Ok(()));
        assert_eq!(*driver.unload_contexts.lock().unwrap(), vec![2]);
        assert_eq!(cached_kernel_count(&launcher), 1);

        driver.context_id.store(1, Ordering::SeqCst);
        assert_eq!(unsafe { launcher.launch(&artifact, &test_launch()) }, Ok(()));
        assert_eq!(driver.load_count.load(Ordering::SeqCst), 2);

        driver.context_id.store(2, Ordering::SeqCst);
        assert_eq!(unsafe { launcher.launch(&artifact, &test_launch()) }, Ok(()));
        assert_eq!(driver.load_count.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn test_cuda_kernel_launcher_clear_context_returns_every_failure() {
        let _cleanup_errors_guard = CLEANUP_ERROR_TEST_LOCK.lock().unwrap();
        drop(Error::take_cleanup_errors());
        let driver = Arc::new(TestCudaDriver::default());
        let mut launcher = test_launcher(driver.clone(), 2);
        for suffix in [1, 2] {
            let artifact = test_artifact_with_bytes(test_cubin(100, &[suffix]), Vec::new());
            assert_eq!(unsafe { launcher.launch(&artifact, &test_launch()) }, Ok(()));
        }

        driver.fail_unload.store(true, Ordering::SeqCst);
        let stream = test_stream(16);
        let Err(Error::Multiple { errors }) = (unsafe { launcher.clear_context(stream) }) else {
            panic!("expected both unload errors")
        };

        // The cache uses a hash map, so the unload order is unspecified.
        let [Error::Internal { message: first, .. }, Error::Internal { message: second, .. }] = errors.as_slice()
        else {
            panic!("expected two internal unload errors, got {errors:?}");
        };
        let mut messages = [first.as_str(), second.as_str()];
        messages.sort_unstable();
        assert_eq!(messages, ["injected CUDA module 1 unload failure", "injected CUDA module 2 unload failure"]);
        assert_eq!(cached_kernel_count(&launcher), 0);
        assert_eq!(launcher.cache_statistics().uncertain_unloads(), 2);
        assert_eq!(unsafe { launcher.clear() }, Ok(()));
        assert!(Error::take_cleanup_errors().is_empty());
    }

    #[test]
    fn test_cuda_kernel_launcher_clear_context_invalid_stream() {
        let driver = Arc::new(TestCudaDriver::default());
        let mut launcher = test_launcher(driver.clone(), 2);
        assert_eq!(unsafe { launcher.launch(&test_artifact(Vec::new()), &test_launch()) }, Ok(()));

        driver.context_matches_stream.store(false, Ordering::SeqCst);
        let stream = test_stream(16);
        assert!(matches!(
            unsafe { launcher.clear_context(stream) },
            Err(Error::InvalidArgument { message, .. })
                if message == "the CUDA stream does not belong to the current CUDA context",
        ));
        assert_eq!(cached_kernel_count(&launcher), 1);
        assert_eq!(driver.unload_count.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn test_cuda_kernel_launcher_clear_context_gpu() {
        let Some(context) = TestContext::new() else { return };
        let mut launcher = CudaKernelLauncher::new(CudaVersion::CUDA_12_0).unwrap();
        let artifact = test_ptx(false);
        assert_eq!(unsafe { launcher.launch(&artifact, &context.launch(41)) }, Ok(()));
        assert_eq!(unsafe { launcher.clear_context(context.stream()) }, Ok(()));
        assert_eq!(context.read(), 42);
        assert_eq!(unsafe { launcher.launch(&artifact, &context.launch(21)) }, Ok(()));
        assert_eq!(context.read(), 22);
        assert_eq!(launcher.cache_statistics().misses(), 2);
        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
    }

    #[test]
    fn test_cuda_kernel_launcher_clear_current_context() {
        let driver = Arc::new(TestCudaDriver::default());
        let mut launcher = test_launcher(driver.clone(), 2);
        let artifact = test_artifact(Vec::new());
        assert_eq!(unsafe { launcher.launch(&artifact, &test_launch()) }, Ok(()));
        driver.context_id.store(2, Ordering::SeqCst);
        assert_eq!(unsafe { launcher.launch(&artifact, &test_launch()) }, Ok(()));

        assert_eq!(unsafe { launcher.clear_current_context() }, Ok(()));
        assert_eq!(*driver.unload_contexts.lock().unwrap(), vec![2]);
        assert_eq!(cached_kernel_count(&launcher), 1);

        driver.current_context_is_null.store(true, Ordering::SeqCst);
        assert!(matches!(
            unsafe { launcher.clear_current_context() },
            Err(Error::InvalidArgument { message, .. })
                if message == "the current CUDA context is a null pointer",
        ));
        driver.current_context_is_null.store(false, Ordering::SeqCst);
        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
    }

    #[test]
    fn test_cuda_kernel_launcher_shutdown() {
        let driver = Arc::new(TestCudaDriver::default());
        let mut launcher = test_launcher(driver.clone(), 1);
        let artifact = test_artifact(Vec::new());
        assert_eq!(unsafe { launcher.launch(&artifact, &test_launch()) }, Ok(()));
        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
        assert_eq!(cached_kernel_count(&launcher), 0);
        assert_eq!(driver.unload_count.load(Ordering::SeqCst), 1);
        assert!(matches!(
            unsafe { launcher.launch(&artifact, &test_launch()) },
            Err(Error::Unavailable { message, .. }) if message == "CUDA kernel launcher has been shut down",
        ));

        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
        assert_eq!(driver.unload_count.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn test_cuda_kernel_launcher_shutdown_retry() {
        let driver = Arc::new(TestCudaDriver::default());
        driver.fail_unload_context.store(1, Ordering::SeqCst);
        let mut launcher = test_launcher(driver.clone(), 1);
        let artifact = test_artifact(Vec::new());
        let launch = test_launch();

        assert_eq!(unsafe { launcher.launch(&artifact, &launch) }, Ok(()));
        assert!(matches!(
            unsafe { launcher.shutdown() },
            Err(Error::Internal { message, .. }) if message == "injected CUDA context activation failure",
        ));
        assert_eq!(cached_kernel_count(&launcher), 1);

        driver.fail_unload_context.store(0, Ordering::SeqCst);
        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
        assert_eq!(cached_kernel_count(&launcher), 0);
    }

    #[test]
    fn test_cuda_kernel_launcher_debug() {
        let driver = Arc::new(TestCudaDriver::default());
        let limits = CudaKernelCacheLimits::new(4, 1024).unwrap();
        let launcher = test_launcher_with_limits(driver, limits);
        assert_eq!(
            format!("{launcher:?}"),
            "CudaKernelLauncher { cuda_version: CudaVersion { encoded: 12090 }, limits: CudaKernelCacheLimits { \
             maximum_entries_per_context_device: 4, maximum_artifact_bytes_per_context_device: 1024 }, \
             partition_count: 0, is_shutdown: false, cache_statistics: CudaKernelCacheStatistics { hits: 0, \
             misses: 0, evictions: 0, uncertain_unloads: 0 } }",
        );
    }

    #[test]
    fn test_cuda_kernel_launcher_drop_cleanup_failure() {
        let _cleanup_errors_guard = CLEANUP_ERROR_TEST_LOCK.lock().unwrap();
        drop(Error::take_cleanup_errors());
        let driver = Arc::new(TestCudaDriver::default());
        let launcher = test_launcher(driver.clone(), 2);
        for suffix in [1, 2] {
            let artifact = test_artifact_with_bytes(test_cubin(100, &[suffix]), Vec::new());
            assert_eq!(unsafe { launcher.launch(&artifact, &test_launch()) }, Ok(()));
        }

        driver.fail_unload.store(true, Ordering::SeqCst);
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(launcher))).is_ok());
        assert_eq!(driver.unload_count.load(Ordering::SeqCst), 2);

        let errors = Error::take_cleanup_errors();
        for expected in ["injected CUDA module 1 unload failure", "injected CUDA module 2 unload failure"] {
            let count = errors
                .iter()
                .filter(|error| matches!(error, Error::Internal { message, .. } if message == expected))
                .count();
            assert_eq!(count, 1, "{expected}");
        }
    }

    #[test]
    fn test_cuda_kernel_cache_scope() {
        let scopes = HashSet::from([
            CudaKernelCacheScope::from(CudaContext::new(std::ptr::dangling_mut(), 1, 2)),
            CudaKernelCacheScope::from(CudaContext::new(std::ptr::dangling_mut(), 5, 2)),
            CudaKernelCacheScope::from(CudaContext::new(std::ptr::dangling_mut(), 1, 6)),
        ]);
        assert_eq!(scopes.len(), 3);
    }

    #[test]
    fn test_cuda_kernel_cache_state_has_capacity() {
        let mut state = CudaKernelCacheState::default();
        let limits = CudaKernelCacheLimits::new(2, 100).unwrap();
        assert!(state.has_capacity(limits, 100));
        assert!(!state.has_capacity(limits, 101));
        assert!(!state.has_capacity(limits, usize::MAX));

        let context = CudaContext::new(std::ptr::dangling_mut(), 1, 0);
        let artifact = test_artifact(Vec::new());
        state.entries.insert(
            artifact.content_address(),
            CudaKernelCacheEntry {
                kernel: Arc::new(CudaLoadedKernel::new(
                    context,
                    std::ptr::dangling_mut(),
                    std::ptr::dangling_mut(),
                    usize::MAX - 10,
                    test_resources(&artifact, None),
                )),
                last_used: 1,
            },
        );

        let huge_limits = CudaKernelCacheLimits::new(4, usize::MAX).unwrap();
        assert!(state.has_capacity(huge_limits, 10));
        assert!(!state.has_capacity(huge_limits, 11));
    }
}
