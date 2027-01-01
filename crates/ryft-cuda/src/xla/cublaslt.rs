//! NVFP4 and MXFP8 matrix products of [cuBLASLt](https://docs.nvidia.com/cuda/cublas/#using-the-cublaslt-api) on
//! resident XLA buffers.
//!
//! [`scaled_matmul`] stages a custom call that contracts two block-quantized matrices and writes the result at its
//! final data type. The product of the two NVFP4 global scales reaches cuBLASLt as a device-resident factor, so no
//! `f32` result is stored, scaled and converted in a separate pass. The CUDA kernel runtime registers the handler and
//! loads the library when a program first executes such a call. A session keeps one library handle per CUDA context
//! because releasing a handle waits for the device.

use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_void};
use std::marker::{PhantomData, PhantomPinned};
use std::ptr;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use libloading::Library;

use ryft_core::{
    ArrayType, BlockQuantizedValue, Concatenate, CustomCall, CustomCallOperation, DataType, DomainTracer,
    DotDimensionNumbers, Fill, Memory, Mul, Pad, ProgramError, ProjectedContext, Reshape, ShardingDimension, Transpose,
    TypeError, Typed, Value,
};
use ryft_pjrt::extensions::ffi::{
    FfiBuffer, FfiBufferType, FfiCallFrame, FfiError, FfiExecutionContext, FfiExecutionStage, FfiHandler, FfiInput,
    FfiOutput, FfiTypeId, XLA_FFI_CallFrame, XLA_FFI_Error,
};
use ryft_xla::{CustomCallOperationExtension, FfiCallFrameExtension, RuntimeRequirement, Session};

use crate::drivers::{CudaContext, CudaDriver, CudaDriverApi};
use crate::ffi::CUstream_st;
use crate::xla::CUDA_KERNEL_CUSTOM_CALL_TARGET;
use crate::{CudaStream, CudaVersion, Error};

/// Value of a staged XLA program in which a [`ryft_core::BlockQuantizer`] stages its calls.
pub(super) type Tracer = DomainTracer<ProjectedContext<Session, ArrayType>>;

/// Custom call target of the cuBLASLt product of two NVFP4 or two MXFP8 matrices.
pub(super) const SCALED_MATMUL_CUSTOM_CALL_TARGET: &str = "ryft.cuda.cublaslt.scaled_matmul";

/// Name of the native type through which the product handler borrows its [`CublasLtRuntime`].
pub(super) const CUBLASLT_RUNTIME_TYPE_NAME: &str = "ryft.cuda.cublaslt.runtime";

/// Type ID under which a session supplies its [`CublasLtRuntime`] to the product handler.
pub(super) const CUBLASLT_RUNTIME_TYPE_ID: FfiTypeId = FfiTypeId::from_name(CUBLASLT_RUNTIME_TYPE_NAME);

/// Number of contracted NVFP4 elements that one tile of block scales covers. cuBLASLt accepts NVFP4 inputs whose
/// contracted extent is a multiple of it.
const TILE_COLUMNS: usize = 64;

/// Number of rows that one tile of block scales covers.
pub(super) const TILE_ROWS: usize = 128;

/// `CUBLAS_STATUS_SUCCESS`.
const SUCCESS: i32 = 0;

/// `CUBLAS_STATUS_NOT_SUPPORTED`.
const NOT_SUPPORTED: i32 = 15;

/// `CUBLAS_OP_T`.
const OPERATION_TRANSPOSE: i32 = 1;

/// `CUBLAS_COMPUTE_32F`.
const COMPUTE_32F: i32 = 68;

/// `CUDA_R_32F`.
const DATA_TYPE_32F: i32 = 0;

/// `CUDA_R_16BF`.
const DATA_TYPE_16BF: i32 = 14;

/// `CUDA_R_8F_E4M3`.
const DATA_TYPE_8F_E4M3: i32 = 28;

/// `CUDA_R_4F_E2M1`.
const DATA_TYPE_4F_E2M1: i32 = 33;

/// `CUBLASLT_POINTER_MODE_DEVICE`.
const POINTER_MODE_DEVICE: i32 = 1;

/// `CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3`.
const MATRIX_SCALE_VEC16_UE4M3: i32 = 1;

/// `CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0`.
const MATRIX_SCALE_VEC32_UE8M0: i32 = 2;

/// `CUBLASLT_MATMUL_DESC_POINTER_MODE`.
const DESCRIPTOR_POINTER_MODE: i32 = 2;

/// `CUBLASLT_MATMUL_DESC_TRANSA`.
const DESCRIPTOR_TRANSPOSE_A: i32 = 3;

/// `CUBLASLT_MATMUL_DESC_TRANSB`.
const DESCRIPTOR_TRANSPOSE_B: i32 = 4;

/// `CUBLASLT_MATMUL_DESC_A_SCALE_POINTER`.
const DESCRIPTOR_A_SCALE_POINTER: i32 = 17;

/// `CUBLASLT_MATMUL_DESC_B_SCALE_POINTER`.
const DESCRIPTOR_B_SCALE_POINTER: i32 = 18;

/// `CUBLASLT_MATMUL_DESC_A_SCALE_MODE`.
const DESCRIPTOR_A_SCALE_MODE: i32 = 31;

/// `CUBLASLT_MATMUL_DESC_B_SCALE_MODE`.
const DESCRIPTOR_B_SCALE_MODE: i32 = 32;

/// `CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES`.
const PREFERENCE_MAX_WORKSPACE_BYTES: i32 = 1;

/// `CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES` through `CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES`, in order.
const PREFERENCE_MIN_ALIGNMENT_BYTES: [i32; 4] = [5, 6, 7, 8];

/// Default minimum alignment that the cuBLASLt heuristic assumes for each matrix address.
const DEFAULT_ALIGNMENT_BYTES: u32 = 256;

/// Required alignment of matrix rows and scale tiles for
/// [block-scaled `FP4` products](https://docs.nvidia.com/cuda/cublas/index.html#cublasltmatmul). MXFP8 products keep
/// the same bound.
const MATRIX_ALIGNMENT_BYTES: usize = 16;

// We represent opaque C types as structs with a particular structure that is following the convention
// suggested in [the Rustonomicon](https://doc.rust-lang.org/nomicon/ffi.html#representing-opaque-structs).
#[repr(C)]
struct CublasLtContext {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

// We represent opaque C types as structs with a particular structure that is following the convention
// suggested in [the Rustonomicon](https://doc.rust-lang.org/nomicon/ffi.html#representing-opaque-structs).
#[repr(C)]
struct CublasLtMatmulDescriptor {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

// We represent opaque C types as structs with a particular structure that is following the convention
// suggested in [the Rustonomicon](https://doc.rust-lang.org/nomicon/ffi.html#representing-opaque-structs).
#[repr(C)]
struct CublasLtMatrixLayout {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

// We represent opaque C types as structs with a particular structure that is following the convention
// suggested in [the Rustonomicon](https://doc.rust-lang.org/nomicon/ffi.html#representing-opaque-structs).
#[repr(C)]
struct CublasLtMatmulPreference {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

/// `cublasLtMatmulHeuristicResult_t`, which starts with the selected `cublasLtMatmulAlgo_t`.
#[repr(C)]
struct CublasLtMatmulHeuristicResult {
    /// Opaque algorithm that the heuristic selected.
    algorithm: [u64; 8],

    /// Workspace that the algorithm requires, in bytes.
    workspace_size: usize,

    /// Status of this result.
    state: i32,

    /// Estimated utilization of the device.
    waves_count: f32,

    /// Storage that the library reserves.
    reserved: [i32; 4],
}

/// cuBLASLt entry points and the driver that selects the context of a handle. Both libraries stay loaded for as long
/// as their function pointers exist.
struct CublasLt {
    /// Keeps cuBLASLt loaded for the lifetime of its function pointers.
    _library: Library,

    /// Validates the stream of each invocation and selects the owning context during cleanup.
    driver: CudaDriver,

    /// Creates a handle in the current CUDA context.
    create: unsafe extern "C" fn(*mut *mut CublasLtContext) -> i32,

    /// Releases a handle.
    destroy: unsafe extern "C" fn(*mut CublasLtContext) -> i32,

    /// Returns the name of a status code.
    status_name: unsafe extern "C" fn(i32) -> *const c_char,

    /// Creates a product descriptor with a computation type and a scale type.
    descriptor_create: unsafe extern "C" fn(*mut *mut CublasLtMatmulDescriptor, i32, i32) -> i32,

    /// Releases a product descriptor.
    descriptor_destroy: unsafe extern "C" fn(*mut CublasLtMatmulDescriptor) -> i32,

    /// Copies an attribute value into a product descriptor.
    descriptor_set_attribute: unsafe extern "C" fn(*mut CublasLtMatmulDescriptor, i32, *const c_void, usize) -> i32,

    /// Creates a column-major matrix layout from a data type, rows, columns and leading dimension.
    layout_create: unsafe extern "C" fn(*mut *mut CublasLtMatrixLayout, i32, u64, u64, i64) -> i32,

    /// Releases a matrix layout.
    layout_destroy: unsafe extern "C" fn(*mut CublasLtMatrixLayout) -> i32,

    /// Creates a search preference.
    preference_create: unsafe extern "C" fn(*mut *mut CublasLtMatmulPreference) -> i32,

    /// Releases a search preference.
    preference_destroy: unsafe extern "C" fn(*mut CublasLtMatmulPreference) -> i32,

    /// Copies an attribute value into a search preference.
    preference_set_attribute: unsafe extern "C" fn(*mut CublasLtMatmulPreference, i32, *const c_void, usize) -> i32,

    /// Selects algorithms for a product.
    heuristic: unsafe extern "C" fn(
        *mut CublasLtContext,
        *mut CublasLtMatmulDescriptor,
        *mut CublasLtMatrixLayout,
        *mut CublasLtMatrixLayout,
        *mut CublasLtMatrixLayout,
        *mut CublasLtMatrixLayout,
        *mut CublasLtMatmulPreference,
        i32,
        *mut CublasLtMatmulHeuristicResult,
        *mut i32,
    ) -> i32,

    /// Enqueues `D = alpha * op(A) * op(B) + beta * C` on a stream.
    matmul: unsafe extern "C" fn(
        *mut CublasLtContext,
        *mut CublasLtMatmulDescriptor,
        *const c_void,
        *const c_void,
        *mut CublasLtMatrixLayout,
        *const c_void,
        *mut CublasLtMatrixLayout,
        *const c_void,
        *const c_void,
        *mut CublasLtMatrixLayout,
        *mut c_void,
        *mut CublasLtMatrixLayout,
        *const [u64; 8],
        *mut c_void,
        usize,
        *mut CUstream_st,
    ) -> i32,
}

impl CublasLt {
    /// Loads the cuBLASLt library of the CUDA major version `version` and resolves every entry point.
    fn load(version: CudaVersion) -> Result<Self, FfiError> {
        let name = format!("libcublasLt.so.{}", version.major());
        let unavailable = |what: &str, error: libloading::Error| {
            FfiError::unavailable(format!("failed to {what} for block-scaled matrix products: {error}"))
        };

        // SAFETY: Load only the vendor library of the PJRT plugin's CUDA version from the trusted search path.
        let library = unsafe { Library::new(&name) }.map_err(|error| unavailable(&format!("load `{name}`"), error))?;

        // Like the kernel launcher, require the baseline of the plugin's CUDA major version.
        let driver = CudaDriver::load(CudaVersion::new(version.major(), 0)?)?;

        macro_rules! symbol {
            // Resolve an entry point of the selected cuBLASLt library.
            ($symbol:literal) => {
                // SAFETY: The field types match the declarations in `cublasLt.h`. The table retains the library.
                *unsafe { library.get(concat!($symbol, "\0").as_bytes()) }
                    .map_err(|error| unavailable(concat!("resolve `", $symbol, "`"), error))?
            };
        }

        let create = symbol!("cublasLtCreate");
        let destroy = symbol!("cublasLtDestroy");
        let status_name = symbol!("cublasLtGetStatusName");
        let descriptor_create = symbol!("cublasLtMatmulDescCreate");
        let descriptor_destroy = symbol!("cublasLtMatmulDescDestroy");
        let descriptor_set_attribute = symbol!("cublasLtMatmulDescSetAttribute");
        let layout_create = symbol!("cublasLtMatrixLayoutCreate");
        let layout_destroy = symbol!("cublasLtMatrixLayoutDestroy");
        let preference_create = symbol!("cublasLtMatmulPreferenceCreate");
        let preference_destroy = symbol!("cublasLtMatmulPreferenceDestroy");
        let preference_set_attribute = symbol!("cublasLtMatmulPreferenceSetAttribute");
        let heuristic = symbol!("cublasLtMatmulAlgoGetHeuristic");
        let matmul = symbol!("cublasLtMatmul");

        Ok(Self {
            _library: library,
            driver,
            create,
            destroy,
            status_name,
            descriptor_create,
            descriptor_destroy,
            descriptor_set_attribute,
            layout_create,
            layout_destroy,
            preference_create,
            preference_destroy,
            preference_set_attribute,
            heuristic,
            matmul,
        })
    }

    /// Converts the status of `operation` to an [`FfiError`] that names it.
    fn check(&self, status: i32, operation: &str) -> Result<(), FfiError> {
        if status == SUCCESS {
            return Ok(());
        }

        // SAFETY: The function returns a pointer to a static string or null for every status value.
        let name = unsafe { (self.status_name)(status) };
        let name = if name.is_null() {
            "an unknown status".into()
        } else {
            // SAFETY: A non-null name is a NUL-terminated string with static lifetime.
            unsafe { CStr::from_ptr(name) }.to_string_lossy()
        };
        let message = format!("`{operation}` failed with {name} ({status})");
        Err(if status == NOT_SUPPORTED { FfiError::unimplemented(message) } else { FfiError::internal(message) })
    }

    /// Records a failed destructor call for [`Error::take_cleanup_errors`] without masking a submission error.
    fn record_cleanup(&self, status: i32, operation: &str) {
        if let Err(error) = self.check(status, operation) {
            Error::integration(error).record_cleanup_error();
        }
    }
}

/// Library handle of one CUDA context. The mutex that holds it serializes the products of that context, so no two
/// threads use the handle at the same time.
struct Handle {
    /// Context kept alive by the PJRT client until after the session has released the handle.
    context: CudaContext,

    /// Library handle created with `context` current.
    raw: *mut CublasLtContext,
}

// SAFETY: A cuBLASLt handle may be used from any thread on which its CUDA context is current.
unsafe impl Send for Handle {}

/// Session state of the cuBLASLt products. It loads the library when a program first needs it, so sessions that never
/// execute a product do not require cuBLASLt.
pub(super) struct CublasLtRuntime {
    /// CUDA version of the PJRT plugin, which selects the library.
    version: CudaVersion,

    /// Entry points of the library, or the error of the attempt to load it.
    api: OnceLock<Result<CublasLt, FfiError>>,

    /// Library handles by the unique ID of their CUDA context. Creating a handle allocates device resources and
    /// releasing one waits for the device, so each context keeps its handle until the session ends.
    handles: Mutex<HashMap<u64, Arc<Mutex<Handle>>>>,
}

impl CublasLtRuntime {
    /// Creates the state for a PJRT plugin built for CUDA `version` without loading the library.
    pub(super) fn new(version: CudaVersion) -> Self {
        Self { version, api: OnceLock::new(), handles: Mutex::new(HashMap::new()) }
    }

    /// Returns the entry points, loading the library on the first call.
    fn api(&self) -> Result<&CublasLt, FfiError> {
        self.api.get_or_init(|| CublasLt::load(self.version)).as_ref().map_err(Clone::clone)
    }

    /// Returns the library handle of the invocation's current CUDA context, creating it on the first call.
    fn handle(&self, context: CudaContext) -> Result<Arc<Mutex<Handle>>, FfiError> {
        let mut handles = self.handles.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(handle) = handles.get(&context.id()) {
            return Ok(Arc::clone(handle));
        }

        let api = self.api()?;
        let mut handle = ptr::null_mut();

        // SAFETY: The output slot is live and the context of the handle is current.
        api.check(unsafe { (api.create)(&mut handle) }, "cublasLtCreate")?;
        let handle = Arc::new(Mutex::new(Handle { context, raw: handle }));
        handles.insert(context.id(), Arc::clone(&handle));
        Ok(handle)
    }
}

impl Drop for CublasLtRuntime {
    fn drop(&mut self) {
        let Some(Ok(api)) = self.api.get() else { return };
        let driver = api.driver.api();
        for handle in self.handles.get_mut().unwrap_or_else(PoisonError::into_inner).values() {
            let handle = handle.lock().unwrap_or_else(PoisonError::into_inner);
            let result = api.driver.with_saved_context(|| {
                // SAFETY: The PJRT client outlives the session and keeps this context alive. If selection fails, leave
                // the handle allocated because destroying it in a different context is invalid.
                let status = unsafe { (driver.context_set_current())(handle.context.handle()) };
                driver.validate_status(status, "cuCtxSetCurrent")?;

                // SAFETY: Every invocation retained this state through completion. No product can use the handle now,
                // and its owning context is current.
                let status = unsafe { (api.destroy)(handle.raw) };
                api.check(status, "cublasLtDestroy").map_err(Error::integration)
            });

            if let Err(error) = result {
                error.record_cleanup_error();
            }
        }
    }
}

/// Descriptors of one product, released in reverse order of creation when the product leaves scope.
struct Product<'o> {
    /// Entry points that created the descriptors.
    api: &'o CublasLt,

    /// Product descriptor.
    descriptor: *mut CublasLtMatmulDescriptor,

    /// Layouts of the first input, the second input and the result.
    layouts: [*mut CublasLtMatrixLayout; 3],

    /// Search preference.
    preference: *mut CublasLtMatmulPreference,
}

impl Drop for Product<'_> {
    fn drop(&mut self) {
        // SAFETY: Each non-null descriptor was created by the same library and is released once. The library copies
        // everything that an enqueued product needs, so releasing the descriptors does not wait for the device.
        unsafe {
            if !self.preference.is_null() {
                self.api
                    .record_cleanup((self.api.preference_destroy)(self.preference), "cublasLtMatmulPreferenceDestroy");
            }
            for layout in self.layouts.into_iter().rev() {
                if !layout.is_null() {
                    self.api.record_cleanup((self.api.layout_destroy)(layout), "cublasLtMatrixLayoutDestroy");
                }
            }
            if !self.descriptor.is_null() {
                self.api.record_cleanup((self.api.descriptor_destroy)(self.descriptor), "cublasLtMatmulDescDestroy");
            }
        }
    }
}

/// Returns the invocation's live, non-capturing stream and verifies that its CUDA context is current.
///
/// # Safety
///
/// The invocation must use CUDA. XLA must keep the stream and its owning context alive through completion of all work
/// submitted by the handler.
pub(super) unsafe fn invocation_stream(
    context: &FfiExecutionContext<'_>,
    driver: &CudaDriver,
) -> Result<(*mut CUstream_st, CudaContext), FfiError> {
    // SAFETY: XLA owns the stream. The constructor rejects null and default handles before any driver call.
    let stream = unsafe { CudaStream::from_c_api(context.stream()?) }?;

    // SAFETY: The invocation owns this handle, which is borrowed only for validation and submission.
    let stream = unsafe { stream.to_c_api() }.cast();

    // SAFETY: The invocation keeps this non-default stream and its context alive during validation.
    let current = unsafe { driver.context_for_stream(stream) }?;

    Ok((stream, current))
}

/// Returns the number of bytes of the tiled block scales of an NVFP4 matrix with `rows` rows and `columns` contracted
/// elements. An MXFP8 matrix has the count of an NVFP4 matrix with as many blocks.
pub(super) const fn tiled_scale_count(rows: usize, columns: usize) -> usize {
    rows.div_ceil(TILE_ROWS) * (columns / TILE_COLUMNS) * 512
}

/// Arranges the block scales `[1, rows, blocks]` of a matrix in the order in which cuBLASLt reads the scales of NVFP4
/// and MXFP8 blocks, and returns them as a vector. A tile holds the scales of 128 rows and 4 consecutive blocks. Within
/// a tile, the scale of block `b` in row `r` has the offset `16 * (r % 32) + 4 * (r / 32) + b`. Tiles are ordered by
/// their rows and then by their blocks. Rows that complete the last tiles hold zeros, or ones for `f8e8m0fnu` scales,
/// which have no zero.
pub(super) fn tile_scales<V>(scales: &V) -> Result<V, ProgramError>
where
    V: Value<Type = ArrayType> + Pad + Reshape + Transpose,
    V::Domain: Fill<f64, V>,
{
    let shape = scales.r#type().static_dimensions().unwrap_or_default();
    let &[1, rows, blocks] = shape.as_slice() else {
        return Err(TypeError::invalid("tiled block scales require a static matrix with a batch extent of one").into());
    };
    let tiles = rows.div_ceil(TILE_ROWS);
    let scales = if rows.is_multiple_of(TILE_ROWS) {
        scales.clone()
    } else {
        // The conversion of zero to `f8e8m0fnu` is NaN, so such scales are padded with ones. This padding constant has
        // no tangent and can inherit the scales' manual variation directly.
        let padding = if scales.r#type().data_type() == DataType::F8E8M0FNU { 1.0f64 } else { 0.0f64 };
        let padding = scales.domain().fill(&scales.r#type().scalar_like()?, padding)?;
        scales.pad(&padding, &[0; 3], &[0, (tiles * TILE_ROWS - rows) as i64, 0], &[0; 3])?
    };
    scales
        .reshape([tiles, 4, 32, blocks / 4, 4])?
        .transpose([0, 3, 2, 1, 4])?
        .reshape([tiles * (blocks / 4) * 512])
}

/// Returns the block scales `[1, rows, blocks]` of a matrix from the vector that [`tile_scales`] produces for it. The
/// matrix must consist of complete tiles. The compiler removes this rearrangement when [`tile_scales`] follows it, so
/// scales that a kernel writes in tiles reach a product without a copy.
pub(super) fn untile_scales<V>(tiled: &V, rows: usize, blocks: usize) -> Result<V, ProgramError>
where
    V: Value<Type = ArrayType> + Reshape + Transpose,
{
    if !rows.is_multiple_of(TILE_ROWS) || !blocks.is_multiple_of(4) {
        return Err(
            TypeError::invalid("tiled block scales of a matrix with incomplete tiles have no matrix order").into()
        );
    }
    tiled
        .reshape([rows / TILE_ROWS, blocks / 4, 32, 4, 4])?
        .transpose([0, 3, 2, 1, 4])?
        .reshape([1, rows, blocks])
}

/// Returns `true` for an array that is whole on each device, in device memory and in row-major order, which is what a
/// handler that receives local buffers requires.
pub(super) fn is_whole_device_array(ty: &ArrayType) -> bool {
    let partitioned = ty.sharding().is_some_and(|sharding| {
        sharding.dimensions().iter().any(|axis| *axis != ShardingDimension::Replicated)
            || !sharding.reduced_axes().is_empty()
            || !sharding.unreduced_axes().is_empty()
    });
    ty.memory() == Memory::Device && ty.has_contiguous_row_major_layout() && !partitioned
}

/// Stages the product `[1, M, K] × [1, N, K] → [1, M, N]` of two NVFP4 or two MXFP8 matrices with cuBLASLt, which
/// accumulates in `f32`, multiplies by both NVFP4 global scales and writes the result at `data_type`. The rounding
/// equals that of an `f32` result that is scaled and then converted.
///
/// Returns `Ok(None)` for a contraction that this call does not accept. It requires unsharded or replicated device
/// arrays that are non-empty and accumulation in `f32`. NVFP4 inputs have `f4e2m1fn` elements with one `f8e4m3fn`
/// scale per 16 contracted elements, a contracted extent that is a multiple of 64 and scalar `f32` global scales. MXFP8
/// inputs have `f8e4m3fn` elements with one `f8e8m0fnu` scale per 32 contracted elements, a contracted extent that is a
/// multiple of 128 and no global scales. The result must have a multiple of eight columns for `bf16` or four columns
/// for `f32`.
///
/// An MXFP8 operand can also contract its middle dimension, as `[1, K, M]` with scales `[1, K / 32, M]`. cuBLASLt then
/// reads the elements in that order, which requires a multiple of 16 for `M`. The call records the orientations as the
/// `ryft.mxfp8.columns` attribute and passes no global factors for MXFP8.
pub(super) fn scaled_matmul(
    lhs: &BlockQuantizedValue<Tracer>,
    rhs: &BlockQuantizedValue<Tracer>,
    dimensions: &DotDimensionNumbers,
    accumulation_type: DataType,
    data_type: DataType,
) -> Result<Option<Tracer>, ProgramError> {
    if accumulation_type != DataType::F32
        || !matches!(dimensions.lhs_contracting_dimensions(), [1] | [2])
        || !matches!(dimensions.rhs_contracting_dimensions(), [1] | [2])
        || dimensions.lhs_batching_dimensions() != [0]
        || dimensions.rhs_batching_dimensions() != [0]
    {
        return Ok(None);
    }

    let element_type = lhs.elements.r#type().data_type();
    let (block_size, scale_type, global_scales) = match (element_type, &lhs.global_scale, &rhs.global_scale) {
        (DataType::F4E2M1FN, Some(lhs_scale), Some(rhs_scale)) => {
            (16, DataType::F8E4M3FN, Some([lhs_scale, rhs_scale]))
        }
        (DataType::F8E4M3FN, None, None) => (32, DataType::F8E8M0FNU, None),
        _ => return Ok(None),
    };

    // The handler receives local buffers, so every input must be whole on each device.
    let mut values = vec![&lhs.elements, &rhs.elements, &lhs.scales, &rhs.scales];
    values.extend(global_scales.into_iter().flatten());
    if !values.into_iter().all(|value| is_whole_device_array(&value.r#type())) {
        return Ok(None);
    }

    let shape = |value: &Tracer| value.r#type().static_dimensions().unwrap_or_default();
    let columns = [dimensions.lhs_contracting_dimensions()[0] == 1, dimensions.rhs_contracting_dimensions()[0] == 1];
    let Some([m, n, k]) = oriented_shape(&shape(&lhs.elements), &shape(&rhs.elements), block_size, data_type, columns)
    else {
        return Ok(None);
    };

    let quantized = |side: &BlockQuantizedValue<Tracer>, rows: usize, column: bool| {
        side.elements.r#type().data_type() == element_type
            && side.scales.r#type().data_type() == scale_type
            && shape(&side.scales) == if column { [1, k / block_size, rows] } else { [1, rows, k / block_size] }
    };
    if !quantized(lhs, m, columns[0])
        || !quantized(rhs, n, columns[1])
        || !global_scales
            .into_iter()
            .flatten()
            .all(|scale| scale.r#type().rank() == 0 && scale.r#type().data_type() == DataType::F32)
    {
        return Ok(None);
    }

    // A custom call cannot infer an invariant result's mesh from its inputs. Preserve the ordinary contraction's
    // placement and change only the precision of the final write.
    let output_type = lhs
        .scaled_dot_output_type(rhs, Some(dimensions), Some(accumulation_type))?
        .with_data_type(data_type);

    // The first factor is the product of both global scales, or one for inputs without them. The second multiplies the
    // previous contents of the result. The constants have no tangent, so the one can inherit the manual variation of
    // the left scales and the zero that of the first factor directly.
    let alpha = match global_scales {
        Some([lhs_scale, rhs_scale]) => lhs_scale.mul(rhs_scale)?,
        None => {
            let one = lhs.scales.r#type().scalar_like()?.with_data_type(DataType::F32);
            lhs.scales.domain().fill(&one, 1.0f64)?
        }
    }
    .reshape([1])?;
    let zero = alpha.domain().fill(&alpha.r#type(), 0.0f64)?;
    let factors = Tracer::concatenate(&[alpha, zero], 0)?;

    let scales = |side: &BlockQuantizedValue<Tracer>, column| {
        if column { tile_scales(&side.scales.transpose([0, 2, 1])?) } else { tile_scales(&side.scales) }
    };
    let (lhs_scales, rhs_scales) = (scales(lhs, columns[0])?, scales(rhs, columns[1])?);
    let operation = CustomCallOperation::new(SCALED_MATMUL_CUSTOM_CALL_TARGET, vec![output_type])
        .with_runtime_requirements([RuntimeRequirement::builtin(CUDA_KERNEL_CUSTOM_CALL_TARGET)])
        .map_err(ProgramError::custom)?;
    let operation = if columns == [false; 2] {
        operation
    } else {
        operation.with_attribute("ryft.mxfp8.columns", columns.map(u8::from).to_vec())
    };
    let inputs = [&lhs.elements, &rhs.elements, &lhs_scales, &rhs_scales, &factors];
    Ok(Tracer::custom_call(&operation, inputs.into_iter().take(if block_size == 32 { 4 } else { 5 }))?.pop())
}

/// Returns `[M, N, K]` like [`product_shape`] for MXFP8 operands whose contracted dimension is the middle one where
/// `columns` says so. A column-blocked operand must also have rows of 16 bytes, which cuBLASLt requires for its
/// leading dimension.
fn oriented_shape<E: Copy + TryInto<usize>>(
    lhs: &[E],
    rhs: &[E],
    block_size: usize,
    data_type: DataType,
    columns: [bool; 2],
) -> Option<[usize; 3]> {
    if columns != [false; 2] && block_size != 32 {
        return None;
    }
    let side = |shape: &[E], col| {
        let &[batch, x, y] = shape else { return None };
        Some(if col { [batch, y, x] } else { [batch, x, y] })
    };
    let [m, n, k] = product_shape(&side(lhs, columns[0])?, &side(rhs, columns[1])?, block_size, data_type)?;
    if (columns[0] && !m.is_multiple_of(MATRIX_ALIGNMENT_BYTES))
        || (columns[1] && !n.is_multiple_of(MATRIX_ALIGNMENT_BYTES))
    {
        return None;
    }
    Some([m, n, k])
}

/// Returns `[M, N, K]` when the two input shapes and the result type admit a product of matrices whose blocks hold
/// `block_size` contracted elements. cuBLASLt reads both matrices with leading dimension `K` and writes the transposed
/// result with leading dimension `N`. Only those two strides must be multiples of 16 bytes. The last tile of `M` rows
/// may be incomplete.
fn product_shape<E: Copy + TryInto<usize>>(
    lhs: &[E],
    rhs: &[E],
    block_size: usize,
    data_type: DataType,
) -> Option<[usize; 3]> {
    // Staging uses `usize` extents. Read the signed FFI extents in place to avoid allocations on each invocation.
    let matrix = |shape: &[E]| {
        let &[batch, rows, columns] = shape else { return None };
        let [Ok(1), Ok(rows), Ok(columns)] = [batch, rows, columns].map(TryInto::try_into) else { return None };
        Some((rows, columns))
    };

    // A tile holds the scales of four consecutive blocks, and the contracted extent must fill whole tiles.
    let (m, k) = matrix(lhs)?;
    let (n, rhs_k) = matrix(rhs)?;
    if m == 0 || n == 0 || k == 0 || k != rhs_k || !k.is_multiple_of(4 * block_size) {
        return None;
    }

    // Bound the padded scale tiles as well as the matrix buffers before computing their extents in either caller.
    m.max(n).checked_next_multiple_of(TILE_ROWS)?.checked_mul(k)?;
    let row_bytes = n.checked_mul(data_type.bit_width() / 8)?;
    m.checked_mul(row_bytes)?;
    (matches!(data_type, DataType::BF16 | DataType::F32) && row_bytes.is_multiple_of(MATRIX_ALIGNMENT_BYTES))
        .then_some([m, n, k])
}

/// Validates the device addresses and returns the alignment available to the heuristic for each of `A`, `B`, `C`, and
/// `D` in cuBLASLt order. The right-hand side input is `A` and the result serves as both `C` and `D`.
fn alignment_preferences(
    lhs: *mut c_void,
    rhs: *mut c_void,
    scales: [*mut c_void; 2],
    factors: *mut c_void,
    output: *mut c_void,
) -> Result<[u32; 4], FfiError> {
    if [lhs, rhs, scales[0], scales[1], output]
        .into_iter()
        .any(|address| address.is_null() || !address.addr().is_multiple_of(MATRIX_ALIGNMENT_BYTES))
    {
        return Err(FfiError::invalid_argument("cuBLASLt requires 16-byte aligned matrix and block scale buffers"));
    }
    if factors.is_null() || !factors.cast::<f32>().is_aligned() {
        return Err(FfiError::invalid_argument("cuBLASLt requires an aligned `f32` buffer for the global factors"));
    }

    Ok([rhs, lhs, output, output]
        .map(|address| 1 << address.addr().trailing_zeros().min(DEFAULT_ALIGNMENT_BYTES.ilog2())))
}

/// Returns the buffer of input `index` after checking its element type and shape.
fn input<'o>(
    frame: &FfiCallFrame<'o>,
    index: usize,
    element_type: FfiBufferType,
    dimensions: &[usize],
) -> Result<FfiBuffer<'o>, FfiError> {
    let FfiInput::Buffer { buffer } = frame.input(index)?;
    buffer.validate_type_and_shape(element_type, dimensions, "cuBLASLt")?;
    Ok(buffer)
}

/// Enqueues the product of a [`SCALED_MATMUL_CUSTOM_CALL_TARGET`] call on the invocation's stream.
fn execute_scaled_matmul(frame: &FfiCallFrame<'_>) -> Result<(), FfiError> {
    if !matches!(frame.input_count(), 4 | 5) || frame.output_count() != 1 {
        return Err(FfiError::invalid_argument("cuBLASLt product requires four or five inputs and one output"));
    }

    let FfiInput::Buffer { buffer: lhs } = frame.input(0)?;
    let FfiInput::Buffer { buffer: rhs } = frame.input(1)?;
    let FfiOutput::Buffer { buffer: output } = frame.output(0)?;
    let (block_size, element_type, scale_type, scale_mode) = match lhs.element_type() {
        FfiBufferType::F4E2M1FN => (16, DATA_TYPE_4F_E2M1, FfiBufferType::F8E4M3FN, MATRIX_SCALE_VEC16_UE4M3),
        FfiBufferType::F8E4M3FN => (32, DATA_TYPE_8F_E4M3, FfiBufferType::F8E8M0FNU, MATRIX_SCALE_VEC32_UE8M0),
        _ => return Err(FfiError::invalid_argument("cuBLASLt product requires `f4e2m1fn` or `f8e4m3fn` elements")),
    };
    let (data_type, output_type) = match output.element_type() {
        FfiBufferType::BF16 => (DataType::BF16, DATA_TYPE_16BF),
        FfiBufferType::F32 => (DataType::F32, DATA_TYPE_32F),
        _ => return Err(FfiError::invalid_argument("cuBLASLt product requires a `bf16` or `f32` result")),
    };
    let mut columns = None;
    for index in 0..frame.attribute_count() {
        if frame.attribute_name(index)? == "ryft.mxfp8.columns" {
            let Some(&[x @ 0..=1, y @ 0..=1]) = frame.attribute(index)?.bytes() else {
                return Err(FfiError::invalid_argument("invalid MXFP8 orientations"));
            };
            if block_size != 32 || columns.replace([x == 1, y == 1]).is_some() {
                return Err(FfiError::invalid_argument("unexpected MXFP8 orientations"));
            }
        }
    }
    let columns = columns.unwrap_or([false; 2]);
    let Some([m, n, k]) = oriented_shape(lhs.dimensions(), rhs.dimensions(), block_size, data_type, columns) else {
        return Err(FfiError::invalid_argument(format!(
            "cuBLASLt product requires non-empty `[1, M, K]` and `[1, N, K]` inputs, a multiple of {} contracted \
             elements and a multiple of 16 bytes per output row",
            4 * block_size,
        )));
    };

    let rhs_shape = if columns[1] { [1, k, n] } else { [1, n, k] };
    rhs.validate_type_and_shape(lhs.element_type(), &rhs_shape, "cuBLASLt")?;

    // The scales of either block size fill the tiles of an NVFP4 matrix with as many blocks.
    let scale_columns = k / block_size * 16;
    let lhs_scales = input(frame, 2, scale_type, &[tiled_scale_count(m, scale_columns)])?;
    let rhs_scales = input(frame, 3, scale_type, &[tiled_scale_count(n, scale_columns)])?;
    // An MXFP8 product has no global scales. cuBLASLt then reads `alpha = 1` and `beta = 0` from this host buffer
    // during the call, which is why the descriptor keeps the host pointer mode for it.
    let mut host_factors = [1f32, 0.0];
    let factors = if frame.input_count() == 5 {
        // SAFETY: Only the address is read. XLA keeps the allocation live through the work on its stream.
        unsafe { input(frame, 4, FfiBufferType::F32, &[2])?.data() }
    } else if block_size == 32 {
        host_factors.as_mut_ptr().cast::<c_void>()
    } else {
        return Err(FfiError::invalid_argument("missing global factors"));
    };

    output.validate_type_and_shape(output.element_type(), &[1, m, n], "cuBLASLt")?;

    // SAFETY: Only the addresses are read. XLA keeps the allocations live through the work on its stream.
    let (lhs, rhs, lhs_scales, rhs_scales, output) =
        unsafe { (lhs.data(), rhs.data(), lhs_scales.data(), rhs_scales.data(), output.data()) };
    let alignments = alignment_preferences(lhs, rhs, [lhs_scales, rhs_scales], factors, output)?;
    let (context, data) = frame.session_runtime_data(CUBLASLT_RUNTIME_TYPE_ID, "cuBLASLt")?;

    // SAFETY: The invocation retains the state that the CUDA kernel runtime registered under this type ID.
    let runtime = unsafe { &*data.cast::<CublasLtRuntime>() };
    let api = runtime.api()?;

    // SAFETY: The provider registers only on CUDA. XLA keeps the stream and its context alive through completion.
    let (stream, current) = unsafe { invocation_stream(&context, &api.driver) }?;
    let shared = runtime.handle(current)?;

    // Serialize use of this context's library handle through algorithm selection and enqueue.
    let guard = shared.lock().unwrap_or_else(PoisonError::into_inner);
    let handle = guard.raw;

    let mut product =
        Product { api, descriptor: ptr::null_mut(), layouts: [ptr::null_mut(); 3], preference: ptr::null_mut() };
    let set = |descriptor, attribute, value: *const c_void, size| {
        // SAFETY: `value` points to `size` readable bytes of the type that the attribute requires.
        api.check(
            unsafe { (api.descriptor_set_attribute)(descriptor, attribute, value, size) },
            "cublasLtMatmulDescSetAttribute",
        )
    };

    // A row-major matrix `[rows, K]` is the column-major matrix `[K, rows]`. With the right input as the transposed
    // first operand, the column-major result `[N, M]` is the row-major result `[M, N]`.
    //
    // SAFETY: The CUDA context of the invocation is current. Every pointer argument refers to a live local or to a
    // handle that the preceding call created, and the product reads and writes only the validated buffers.
    unsafe {
        api.check(
            (api.descriptor_create)(&mut product.descriptor, COMPUTE_32F, DATA_TYPE_32F),
            "cublasLtMatmulDescCreate",
        )?;
        let integer = size_of::<i32>();
        let (transpose, pointer_mode) = (OPERATION_TRANSPOSE, POINTER_MODE_DEVICE);
        if !columns[1] {
            set(product.descriptor, DESCRIPTOR_TRANSPOSE_A, (&raw const transpose).cast(), integer)?;
        }
        if columns[0] {
            set(product.descriptor, DESCRIPTOR_TRANSPOSE_B, (&raw const transpose).cast(), integer)?;
        }
        if frame.input_count() == 5 {
            set(product.descriptor, DESCRIPTOR_POINTER_MODE, (&raw const pointer_mode).cast(), integer)?;
        }
        set(product.descriptor, DESCRIPTOR_A_SCALE_MODE, (&raw const scale_mode).cast(), integer)?;
        set(product.descriptor, DESCRIPTOR_B_SCALE_MODE, (&raw const scale_mode).cast(), integer)?;
        let pointer = size_of::<*mut c_void>();
        set(product.descriptor, DESCRIPTOR_A_SCALE_POINTER, (&raw const rhs_scales).cast(), pointer)?;
        set(product.descriptor, DESCRIPTOR_B_SCALE_POINTER, (&raw const lhs_scales).cast(), pointer)?;

        let (m, n, k) = (m as u64, n as u64, k as u64);
        let a = if columns[1] { (element_type, n, k) } else { (element_type, k, n) };
        let b = if columns[0] { (element_type, m, k) } else { (element_type, k, m) };
        let layouts = [a, b, (output_type, n, m)];
        for (layout, (data_type, rows, columns)) in product.layouts.iter_mut().zip(layouts) {
            api.check(
                (api.layout_create)(layout, data_type, rows, columns, rows as i64),
                "cublasLtMatrixLayoutCreate",
            )?;
        }

        // The NVFP4 and MXFP8 algorithms need no workspace, which keeps every allocation of the product in XLA's
        // buffers.
        api.check((api.preference_create)(&mut product.preference), "cublasLtMatmulPreferenceCreate")?;
        let workspace = 0u64;
        api.check(
            (api.preference_set_attribute)(
                product.preference,
                PREFERENCE_MAX_WORKSPACE_BYTES,
                (&raw const workspace).cast(),
                size_of::<u64>(),
            ),
            "cublasLtMatmulPreferenceSetAttribute",
        )?;

        // The heuristic never sees the device addresses. Lower only the preferences that a buffer cannot meet.
        for (attribute, alignment) in PREFERENCE_MIN_ALIGNMENT_BYTES.into_iter().zip(alignments) {
            if alignment < DEFAULT_ALIGNMENT_BYTES {
                api.check(
                    (api.preference_set_attribute)(
                        product.preference,
                        attribute,
                        (&raw const alignment).cast(),
                        size_of::<u32>(),
                    ),
                    "cublasLtMatmulPreferenceSetAttribute",
                )?;
            }
        }

        let [a, b, c] = product.layouts;
        let mut result = std::mem::zeroed::<CublasLtMatmulHeuristicResult>();
        let mut count = 0;
        api.check(
            (api.heuristic)(handle, product.descriptor, a, b, c, c, product.preference, 1, &mut result, &mut count),
            "cublasLtMatmulAlgoGetHeuristic",
        )?;
        if count == 0 || result.workspace_size != 0 {
            return Err(FfiError::unimplemented(
                "cuBLASLt has no block-scaled algorithm without a workspace for this product",
            ));
        }
        api.check(result.state, "cublasLtMatmulAlgoGetHeuristic")?;

        let beta = factors.cast::<f32>().add(1).cast::<c_void>().cast_const();
        api.check(
            (api.matmul)(
                handle,
                product.descriptor,
                factors,
                rhs,
                a,
                lhs,
                b,
                beta,
                output,
                c,
                output,
                c,
                &result.algorithm,
                ptr::null_mut(),
                0,
                stream,
            ),
            "cublasLtMatmul",
        )
    }
}

/// Typed XLA FFI entry point of [`SCALED_MATMUL_CUSTOM_CALL_TARGET`].
///
/// # Safety
///
/// `frame` must be a valid pointer to an XLA-owned [`XLA_FFI_CallFrame`] for the duration of this callback, as required
/// by [`FfiHandler::dispatch`] and [`FfiCallFrame::from_c_api`].
pub(super) unsafe extern "C" fn scaled_matmul_handler(frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
    // SAFETY: XLA supplies a call frame that outlives this invocation.
    unsafe {
        FfiHandler::dispatch(frame, FfiTypeId::UNKNOWN, |frame| match frame.stage() {
            FfiExecutionStage::Execution => execute_scaled_matmul(frame),
            _ => Ok(()),
        })
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Array, Layout, LogicalMesh, MeshAxis, MeshAxisType, ParameterProjection, ScaledDot, Sharding, Slice,
        StagedFunction, TiledLayout, composite,
    };
    use ryft_pjrt::extensions::ffi::{
        XLA_FFI_Buffer, XLA_FFI_DataType_BF16, XLA_FFI_DataType_F4E2M1FN, XLA_FFI_DataType_F8E4M3FN,
        XLA_FFI_DataType_F8E8M0FNU, XLA_FFI_DataType_F32,
    };
    use ryft_xla::{CompilationOptions, Error as XlaError, Platform, Type};

    #[cfg(any(feature = "cuda-12", feature = "cuda-13"))]
    use ryft_core::ConvertElementType;
    #[cfg(any(feature = "cuda-12", feature = "cuda-13"))]
    use ryft_xla::{Array as XlaArray, RuntimeExtensions, Value as XlaValue};

    use crate::xla::tests::{scalar_buffer, with_cuda_test_frame};

    #[cfg(any(feature = "cuda-12", feature = "cuda-13"))]
    use crate::xla::runtime_provider;
    #[cfg(any(feature = "cuda-12", feature = "cuda-13"))]
    use crate::xla::tests::cuda_client;

    use super::*;

    /// Returns the offset at which cuBLASLt reads the scale of block `block` in row `row` of a matrix with `blocks`
    /// blocks per row.
    fn offset(row: usize, block: usize, blocks: usize) -> usize {
        ((row / 128) * (blocks / 4) + block / 4) * 512 + row % 32 * 16 + row % 128 / 32 * 4 + block % 4
    }

    #[test]
    fn test_tiled_scale_count() {
        assert_eq!(tiled_scale_count(128, 64), 512);
        assert_eq!(tiled_scale_count(256, 128), 2048);
        assert_eq!(tiled_scale_count(1, 64), 512);
        assert_eq!(tiled_scale_count(129, 192), 3072);
    }

    #[test]
    fn test_tile_scales() {
        // Two tiles of rows and two tiles of blocks give every scale a distinct value and a distinct tile.
        let (rows, blocks) = (256, 8);
        let values = (0..rows * blocks).map(|index| index as f32).collect::<Vec<_>>();
        let scales = Array::from_elements(ArrayType::new_static(DataType::F32, [1, rows, blocks]), &values).unwrap();
        let tiled = tile_scales(&scales).unwrap();
        assert_eq!(tiled.r#type().into_owned(), ArrayType::new_static(DataType::F32, [tiled_scale_count(rows, 128)]));
        let tiled = tiled.elements::<f32>().unwrap();
        for row in 0..rows {
            for block in 0..blocks {
                assert_eq!(tiled[offset(row, block, blocks)], values[row * blocks + block]);
            }
        }

        // The rows that complete the last tile hold zeros.
        let (rows, blocks) = (130, 4);
        let values = (0..rows * blocks).map(|index| 1.0 + index as f32).collect::<Vec<_>>();
        let scales = Array::from_elements(ArrayType::new_static(DataType::F32, [1, rows, blocks]), &values).unwrap();
        let tiled = tile_scales(&scales).unwrap().elements::<f32>().unwrap();
        assert_eq!(tiled.len(), 1024);
        for row in 0..256 {
            for block in 0..blocks {
                let expected = if row < rows { values[row * blocks + block] } else { 0.0 };
                assert_eq!(tiled[offset(row, block, blocks)], expected);
            }
        }

        // `f8e8m0fnu` has no zero, so the rows that complete the last tile of such scales hold ones, whose code is 127.
        let codes = (0..rows * blocks).map(|index| (index % 127) as u8).collect::<Vec<_>>();
        let scales = Array::new(ArrayType::new_static(DataType::F8E8M0FNU, [1, rows, blocks]), codes.clone()).unwrap();
        let tiled = tile_scales(&scales).unwrap();
        for row in 0..256 {
            for block in 0..blocks {
                let expected = if row < rows { codes[row * blocks + block] } else { 127 };
                assert_eq!(tiled.storage_bytes()[offset(row, block, blocks)], expected);
            }
        }

        let vector = Array::from_elements(ArrayType::new_static(DataType::F32, [4]), &[0.0f32; 4]).unwrap();
        assert_eq!(
            tile_scales(&vector),
            Err(TypeError::invalid("tiled block scales require a static matrix with a batch extent of one").into()),
        );
    }

    #[test]
    fn test_untile_scales() {
        let (rows, blocks) = (256, 8);
        let values = (0..rows * blocks).map(|index| index as f32).collect::<Vec<_>>();
        let scales = Array::from_elements(ArrayType::new_static(DataType::F32, [1, rows, blocks]), &values).unwrap();
        let tiled = tile_scales(&scales).unwrap();
        assert_eq!(untile_scales(&tiled, rows, blocks), Ok(scales));

        // Padding has no place in the matrix, so incomplete tiles have no matrix order.
        let error =
            TypeError::invalid("tiled block scales of a matrix with incomplete tiles have no matrix order").into();
        assert_eq!(untile_scales(&tiled, 130, 8), Err(error));
    }

    #[test]
    fn test_is_whole_device_array() {
        let matrix = ArrayType::new_static(DataType::BF16, [1, 128, 64]);
        assert!(is_whole_device_array(&matrix));
        assert!(!is_whole_device_array(&matrix.clone().with_memory(Memory::Host { pinned: true })));
        let column_major = Layout::Tiled(TiledLayout::new(vec![0, 1, 2], vec![]));
        assert!(!is_whole_device_array(&matrix.clone().with_layout(column_major)));

        // A device holds a replicated array as a whole, including when the array varies along a manual axis.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("a", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let replicated = Sharding::replicated(mesh.clone(), 3);
        assert!(is_whole_device_array(&matrix.clone().with_sharding(replicated.clone()).unwrap()));
        let varying = replicated.clone().with_varying_manual_axes(["a"]).unwrap();
        assert!(is_whole_device_array(&matrix.clone().with_sharding(varying).unwrap()));
        let pending = replicated.with_unreduced_axes(["a"]).unwrap();
        assert!(!is_whole_device_array(&matrix.clone().with_sharding(pending).unwrap()));
        let rows = Sharding::new(
            mesh,
            vec![ShardingDimension::replicated(), ShardingDimension::sharded(["a"]), ShardingDimension::replicated()],
        )
        .unwrap();
        assert!(!is_whole_device_array(&matrix.with_sharding(rows).unwrap()));
    }

    #[test]
    fn test_scaled_matmul() -> Result<(), XlaError> {
        let session = Session::builder().client(Platform::Cpu.client(None)?).build()?;
        let types = [
            ArrayType::new_static(DataType::F4E2M1FN, [1, 130, 64]),
            ArrayType::new_static(DataType::F8E4M3FN, [1, 130, 4]),
            ArrayType::new_static(DataType::F4E2M1FN, [1, 256, 64]),
            ArrayType::new_static(DataType::F8E4M3FN, [1, 256, 4]),
            ArrayType::new_static(DataType::F4E2M1FN, [1, 136, 32]),
            ArrayType::new_static(DataType::F8E4M3FN, [1, 136, 2]),
            ArrayType::new_static(DataType::F4E2M1FN, [1, 0, 64]),
            ArrayType::new_static(DataType::F8E4M3FN, [1, 0, 4]),
            ArrayType::scalar(DataType::F32),
            ArrayType::scalar(DataType::BF16),
            ArrayType::new_static(DataType::F8E4M3FN, [1, 130, 128]),
            ArrayType::new_static(DataType::F8E8M0FNU, [1, 130, 4]),
            ArrayType::new_static(DataType::F8E4M3FN, [1, 256, 128]),
            ArrayType::new_static(DataType::F8E8M0FNU, [1, 256, 4]),
        ];
        let staged = StagedFunction::<Session, Vec<Type>, Vec<Type>>::stage(
            |_, _, arguments| {
                let arguments = arguments.project_parameters::<ArrayType>()?;
                let function = composite(|arguments: Vec<Tracer>| {
                    let [
                        lhs,
                        lhs_scales,
                        rhs,
                        rhs_scales,
                        narrow,
                        narrow_scales,
                        empty,
                        empty_scales,
                        scale,
                        wide_scale,
                        bytes,
                        byte_scales,
                        rhs_bytes,
                        rhs_byte_scales,
                    ]: [Tracer; 14] = arguments.try_into().unwrap();
                    let quantized = |elements: &Tracer, scales: &Tracer, scale: &Tracer| {
                        BlockQuantizedValue::new(elements.clone(), scales.clone()).with_global_scale(scale.clone())
                    };
                    let (lhs, rhs) = (quantized(&lhs, &lhs_scales, &scale), quantized(&rhs, &rhs_scales, &scale));
                    let dimensions = DotDimensionNumbers::new(vec![2], vec![2], vec![0], vec![0]);
                    let product = |lhs: &BlockQuantizedValue<Tracer>, rhs: &BlockQuantizedValue<Tracer>| {
                        scaled_matmul(lhs, rhs, &dimensions, DataType::F32, DataType::BF16)
                    };

                    // cuBLASLt serves contractions of whole rows whose extent is a multiple of 64.
                    let narrow = quantized(&narrow, &narrow_scales, &scale);
                    assert!(product(&narrow, &narrow)?.is_none());
                    assert!(product(&quantized(&empty, &empty_scales, &scale), &rhs)?.is_none());
                    let other = DotDimensionNumbers::new(vec![1], vec![1], vec![0], vec![0]);
                    assert!(scaled_matmul(&lhs, &rhs, &other, DataType::F32, DataType::BF16)?.is_none());
                    assert!(scaled_matmul(&lhs, &rhs, &dimensions, DataType::BF16, DataType::BF16)?.is_none());
                    assert!(scaled_matmul(&lhs, &rhs, &dimensions, DataType::F32, DataType::F64)?.is_none());

                    // The product multiplies by both global scales, which must be `f32` scalars.
                    let unscaled = BlockQuantizedValue::new(lhs.elements.clone(), lhs.scales.clone());
                    assert!(product(&unscaled, &rhs)?.is_none());
                    assert!(product(&quantized(&lhs.elements, &lhs.scales, &wide_scale), &rhs)?.is_none());
                    assert!(product(&quantized(&lhs.elements, &rhs.scales, &scale), &rhs)?.is_none());

                    // The right-hand side row count determines the byte stride of the output. A row of 132 values is
                    // aligned only in `f32`.
                    for (columns, single, rounded) in [(130, false, false), (132, true, false), (136, true, true)] {
                        let right = quantized(
                            &rhs.elements.slice_axis(1, 0, columns, 1)?,
                            &rhs.scales.slice_axis(1, 0, columns, 1)?,
                            &scale,
                        );
                        let full = scaled_matmul(&lhs, &right, &dimensions, DataType::F32, DataType::F32)?;
                        assert_eq!(full.is_some(), single);
                        assert_eq!(product(&lhs, &right)?.is_some(), rounded);
                    }

                    let single = scaled_matmul(&lhs, &rhs, &dimensions, DataType::F32, DataType::F32)?.unwrap();
                    assert_eq!(single.r#type().into_owned(), ArrayType::new_static(DataType::F32, [1, 130, 256]));
                    let output = product(&lhs, &rhs)?.unwrap();
                    assert_eq!(output.r#type().into_owned(), ArrayType::new_static(DataType::BF16, [1, 130, 256]));

                    // MXFP8 matrices have one `f8e8m0fnu` scale per 32 contracted elements, whose extent is a multiple
                    // of 128, and no global scales.
                    let mxfp8_lhs = BlockQuantizedValue::new(bytes.clone(), byte_scales);
                    let mxfp8_rhs = BlockQuantizedValue::new(rhs_bytes, rhs_byte_scales);
                    assert!(product(&mxfp8_lhs.clone().with_global_scale(scale.clone()), &mxfp8_rhs)?.is_none());
                    assert!(product(&BlockQuantizedValue::new(bytes, lhs.scales.clone()), &mxfp8_rhs)?.is_none());
                    let half = |side: &BlockQuantizedValue<Tracer>| {
                        let elements = side.elements.slice_axis(2, 0, 64, 1)?;
                        Ok::<_, ProgramError>(BlockQuantizedValue::new(elements, side.scales.slice_axis(2, 0, 2, 1)?))
                    };
                    assert!(product(&half(&mxfp8_lhs)?, &half(&mxfp8_rhs)?)?.is_none());

                    // Both sides have the format of the left one. These MXFP8 elements have the shape, the block scales
                    // and the global scale of an NVFP4 right-hand side.
                    let mixed = quantized(&mxfp8_rhs.elements.slice_axis(2, 0, 64, 1)?, &rhs.scales, &scale);
                    assert!(product(&lhs, &mixed)?.is_none());

                    let mxfp8 = product(&mxfp8_lhs, &mxfp8_rhs)?.unwrap();
                    assert_eq!(mxfp8.r#type().into_owned(), ArrayType::new_static(DataType::BF16, [1, 130, 256]));
                    Ok(vec![output, single, mxfp8])
                });
                Ok(function.call(arguments)?.into_iter().map(|output| output.into_value()).collect())
            },
            vec![],
            types.iter().cloned().map(Type::from).collect(),
            CompilationOptions::new(session.mesh([])?),
        )
        .unwrap();

        // The session of a program with a product must supply the CUDA kernel runtime, which executes it.
        let lowered = staged.lower(&session)?;
        assert_eq!(
            lowered.lowered_program().invocation().runtime_requirements(),
            &[RuntimeRequirement::builtin(CUDA_KERNEL_CUSTOM_CALL_TARGET)],
        );
        Ok(())
    }

    #[test]
    fn test_scaled_matmul_placement() -> Result<(), XlaError> {
        let session = Session::builder().client(Platform::Cpu.client(None)?).build()?;
        let mesh = LogicalMesh::new(vec![MeshAxis::new("a", 2, MeshAxisType::Manual)?])?;
        let replicated = Sharding::replicated(mesh.clone(), 3);
        let varying = replicated.clone().with_varying_manual_axes(["a"])?;
        let partitioned = Sharding::new(
            mesh.clone(),
            vec![ShardingDimension::Replicated, ShardingDimension::sharded(["a"]), ShardingDimension::Replicated],
        )?;
        let matrix = ArrayType::new_static(DataType::F4E2M1FN, [1, 136, 64]);
        let scales = ArrayType::new_static(DataType::F8E4M3FN, [1, 136, 4]);
        let scalar = ArrayType::scalar(DataType::F32);
        let types = [
            matrix.clone().with_sharding(replicated.clone())?,
            scales.clone().with_sharding(replicated.clone())?,
            matrix.with_sharding(partitioned)?,
            scales.with_sharding(varying.clone())?,
            scalar.clone().with_sharding(replicated.scalar_coefficient())?,
            scalar.with_sharding(varying.scalar_coefficient())?,
        ];

        StagedFunction::<Session, Vec<Type>, Vec<Type>>::stage(
            |_, _, arguments| {
                let function = composite(move |arguments: Vec<Tracer>| {
                    let [matrix, blocks, partitioned, varying_blocks, scale, varying_scale]: [Tracer; 6] =
                        arguments.try_into().unwrap();
                    let dimensions = DotDimensionNumbers::new(vec![2], vec![2], vec![0], vec![0]);
                    let lhs = BlockQuantizedValue::new(matrix.clone(), blocks.clone()).with_global_scale(scale.clone());
                    let sharded =
                        BlockQuantizedValue::new(partitioned, blocks.clone()).with_global_scale(scale.clone());
                    assert!(scaled_matmul(&lhs, &sharded, &dimensions, DataType::F32, DataType::BF16)?.is_none());

                    // Either kind of scale can contribute variation to a product of replicated matrices.
                    let mut outputs = Vec::new();
                    for (blocks, factor, sharding) in [
                        (&blocks, &scale, &replicated),
                        (&varying_blocks, &scale, &varying),
                        (&blocks, &varying_scale, &varying),
                    ] {
                        let rhs =
                            BlockQuantizedValue::new(matrix.clone(), blocks.clone()).with_global_scale(factor.clone());
                        let portable = lhs.scaled_dot(&rhs, Some(&dimensions), Some(DataType::F32))?;
                        let product = scaled_matmul(&lhs, &rhs, &dimensions, DataType::F32, DataType::BF16)?.unwrap();
                        assert_eq!(product.r#type().sharding(), Some(sharding));
                        assert_eq!(
                            product.r#type().into_owned(),
                            portable.r#type().into_owned().with_data_type(DataType::BF16)
                        );
                        outputs.push(product);
                    }
                    Ok(outputs)
                });
                let outputs = function.call(arguments.project_parameters::<ArrayType>()?)?;
                Ok(outputs.into_iter().map(|output| output.into_value()).collect())
            },
            vec![],
            types.into_iter().map(Type::from).collect(),
            CompilationOptions::new(session.mesh([])?),
        )?;
        Ok(())
    }

    #[test]
    fn test_product_shape() {
        let lhs = [1i64, 130, 64];
        assert_eq!(product_shape(&lhs, &[1, 256, 64], 16, DataType::F32), Some([130, 256, 64]));
        assert_eq!(product_shape(&lhs, &[1, -256, 64], 16, DataType::F32), None);
        assert_eq!(product_shape(&lhs, &[1, 256, 128], 16, DataType::F32), None);
        assert_eq!(product_shape(&lhs, &[1, i64::MAX - 7, 64], 16, DataType::F32), None);

        // Four blocks of 32 elements fill a tile of 128 contracted elements.
        assert_eq!(product_shape(&lhs, &[1, 256, 64], 32, DataType::F32), None);
        assert_eq!(product_shape(&[1i64, 130, 128], &[1, 256, 128], 32, DataType::F32), Some([130, 256, 128]));
    }

    #[test]
    fn test_oriented_shape() {
        let (rows, columns) = ([1i64, 144, 128], [1i64, 128, 144]);
        assert_eq!(oriented_shape(&rows, &rows, 32, DataType::F32, [false; 2]), Some([144, 144, 128]));
        assert_eq!(oriented_shape(&columns, &rows, 32, DataType::F32, [true, false]), Some([144, 144, 128]));
        assert_eq!(oriented_shape(&rows, &columns, 32, DataType::F32, [false, true]), Some([144, 144, 128]));
        assert_eq!(oriented_shape(&columns, &columns, 32, DataType::F32, [true; 2]), Some([144, 144, 128]));

        // A column-blocked operand contracts its middle dimension, whose rows cuBLASLt reads at 16-byte alignment.
        assert_eq!(oriented_shape(&rows, &rows, 32, DataType::F32, [true, false]), None);
        assert_eq!(oriented_shape(&[1i64, 128, 136], &rows, 32, DataType::F32, [true, false]), None);

        // NVFP4 operands contract only their last dimension.
        assert_eq!(oriented_shape(&[1i64, 64, 144], &[1, 144, 64], 16, DataType::F32, [true, false]), None);
        assert_eq!(
            oriented_shape(&[1i64, 144, 64], &[1, 144, 64], 16, DataType::F32, [false; 2]),
            Some([144, 144, 64])
        );
    }

    #[test]
    fn test_alignment_preferences() {
        // These addresses are inspected only on the host. The right-hand side input is matrix A, and the two
        // descriptors of the output share a buffer whose alignment exceeds the default.
        let [lhs, rhs, scale, factors, output] = [0x40, 0x30, 0x10, 0x04, 0x200].map(ptr::without_provenance_mut);
        assert_eq!(alignment_preferences(lhs, rhs, [scale; 2], factors, output), Ok([16, 64, 256, 256]));
        assert!(matches!(
            alignment_preferences(lhs, rhs, [scale, factors], factors, output),
            Err(FfiError::InvalidArgument { message, .. })
                if message == "cuBLASLt requires 16-byte aligned matrix and block scale buffers",
        ));
        assert!(matches!(
            alignment_preferences(lhs, rhs, [scale; 2], ptr::null_mut(), output),
            Err(FfiError::InvalidArgument { message, .. })
                if message == "cuBLASLt requires an aligned `f32` buffer for the global factors",
        ));
    }

    #[test]
    fn test_execute_scaled_matmul() {
        // A caller can supply a malformed frame independently of the staging checks. Reject both an invalid stride and
        // an offset into a valid allocation before requesting a CUDA context.
        let buffer = |element_type, dimensions: &'static [i64]| {
            Some(XLA_FFI_Buffer {
                rank: dimensions.len() as i64,
                dimensions: dimensions.as_ptr(),
                ..scalar_buffer(element_type, 0x100)
            })
        };
        let mut inputs = [
            buffer(XLA_FFI_DataType_F4E2M1FN, &[1, 130, 64]),
            buffer(XLA_FFI_DataType_F4E2M1FN, &[1, 132, 64]),
            buffer(XLA_FFI_DataType_F8E4M3FN, &[1024]),
            buffer(XLA_FFI_DataType_F8E4M3FN, &[1024]),
            buffer(XLA_FFI_DataType_F32, &[2]),
        ];
        let mut outputs = [buffer(XLA_FFI_DataType_BF16, &[1, 130, 132])];
        assert!(matches!(
            with_cuda_test_frame(&[], &mut inputs, &mut outputs, execute_scaled_matmul),
            Err(FfiError::InvalidArgument { message, .. })
                if message == "cuBLASLt product requires non-empty `[1, M, K]` and `[1, N, K]` inputs, a multiple of \
                               64 contracted elements and a multiple of 16 bytes per output row",
        ));

        outputs[0] = buffer(XLA_FFI_DataType_F32, &[1, 130, 132]);
        inputs[0].as_mut().unwrap().data = ptr::without_provenance_mut(0x104);
        assert!(matches!(
            with_cuda_test_frame(&[], &mut inputs, &mut outputs, execute_scaled_matmul),
            Err(FfiError::InvalidArgument { message, .. })
                if message == "cuBLASLt requires 16-byte aligned matrix and block scale buffers",
        ));

        // The element type of the left matrix selects the format. An MXFP8 tile covers 128 contracted elements.
        inputs[0] = buffer(XLA_FFI_DataType_F8E4M3FN, &[1, 130, 64]);
        inputs[1] = buffer(XLA_FFI_DataType_F8E4M3FN, &[1, 132, 64]);
        assert!(matches!(
            with_cuda_test_frame(&[], &mut inputs, &mut outputs, execute_scaled_matmul),
            Err(FfiError::InvalidArgument { message, .. })
                if message == "cuBLASLt product requires non-empty `[1, M, K]` and `[1, N, K]` inputs, a multiple of \
                               128 contracted elements and a multiple of 16 bytes per output row",
        ));
        inputs[0] = buffer(XLA_FFI_DataType_F32, &[1, 130, 64]);
        assert!(matches!(
            with_cuda_test_frame(&[], &mut inputs, &mut outputs, execute_scaled_matmul),
            Err(FfiError::InvalidArgument { message, .. })
                if message == "cuBLASLt product requires `f4e2m1fn` or `f8e4m3fn` elements",
        ));

        // The right matrix must have the element type of the left one.
        inputs[0] = buffer(XLA_FFI_DataType_F4E2M1FN, &[1, 130, 64]);
        assert!(matches!(
            with_cuda_test_frame(&[], &mut inputs, &mut outputs, execute_scaled_matmul),
            Err(FfiError::InvalidArgument { message, .. })
                if message == "cuBLASLt buffer differs from its declared element type or shape",
        ));

        // MXFP8 scales are `f8e8m0fnu`. The scale buffers have the size that these matrices require. With their type
        // corrected, the frame passes every type and shape check and fails at the address of the left matrix.
        inputs[0] = buffer(XLA_FFI_DataType_F8E4M3FN, &[1, 130, 128]);
        inputs[1] = buffer(XLA_FFI_DataType_F8E4M3FN, &[1, 132, 128]);
        assert!(matches!(
            with_cuda_test_frame(&[], &mut inputs, &mut outputs, execute_scaled_matmul),
            Err(FfiError::InvalidArgument { message, .. })
                if message == "cuBLASLt buffer differs from its declared element type or shape",
        ));
        inputs[2] = buffer(XLA_FFI_DataType_F8E8M0FNU, &[1024]);
        inputs[3] = buffer(XLA_FFI_DataType_F8E8M0FNU, &[1024]);
        inputs[0].as_mut().unwrap().data = ptr::without_provenance_mut(0x104);
        assert!(matches!(
            with_cuda_test_frame(&[], &mut inputs, &mut outputs, execute_scaled_matmul),
            Err(FfiError::InvalidArgument { message, .. })
                if message == "cuBLASLt requires 16-byte aligned matrix and block scale buffers",
        ));
    }

    #[cfg(any(feature = "cuda-12", feature = "cuda-13"))]
    #[test]
    fn test_scaled_matmul_handler() -> Result<(), XlaError> {
        let Some((_, client)) = cuda_client()? else { return Ok(()) };

        // SAFETY: This test submits only cuBLASLt products.
        let provider = unsafe { runtime_provider() };
        let extensions = RuntimeExtensions::new().with_provider(provider)?;
        let session = Session::builder().client(client).runtime_extensions(extensions).build()?;

        // Every value and scale is a power of two or a small multiple of one, so the products and their sums are exact
        // in `f32`. The left matrix has an incomplete tile of rows, and both have two tiles of blocks.
        const VALUES: [f32; 16] =
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];
        const SCALES: [f32; 4] = [1.0, 2.0, 0.5, 0.25];
        const MAGNITUDES: [u8; 8] = [0x00, 0x30, 0x38, 0x3c, 0x40, 0x44, 0x48, 0x4c];
        let (m, n) = (130, 256);
        for (block_size, element_type, scale_type, scale_codes, global_scales) in [
            (16, DataType::F4E2M1FN, DataType::F8E4M3FN, [0x38, 0x40, 0x30, 0x28], Some([0.5f32, 4.0f32])),
            (32, DataType::F8E4M3FN, DataType::F8E8M0FNU, [127, 128, 126, 125], None),
        ] {
            let k = 8 * block_size;
            let codes = |rows: usize, seed: usize| {
                (0..rows * k).map(|index| ((index * 7 + index / k * 3 + seed) % 16) as u8).collect::<Vec<_>>()
            };
            let scales = |rows: usize, seed: usize| {
                (0..rows * 8)
                    .map(|index| (index * 5 + index / 8 + index / 256 + index % 8 / 4 + seed) % 4)
                    .collect::<Vec<_>>()
            };
            let (lhs_codes, rhs_codes) = (codes(m, 1), codes(n, 4));
            let (lhs_scales, rhs_scales) = (scales(m, 0), scales(n, 3));
            let factor = global_scales.map_or(1.0, |[lhs_scale, rhs_scale]| lhs_scale * rhs_scale);
            let value = |codes: &[u8], scales: &[usize], row: usize, column: usize| {
                VALUES[codes[row * k + column] as usize] * SCALES[scales[row * 8 + column / block_size]]
            };
            let mut expected = vec![0.0f32; m * n];
            for row in 0..m {
                for column in 0..n {
                    let sum = (0..k)
                        .map(|index| {
                            value(&lhs_codes, &lhs_scales, row, index) * value(&rhs_codes, &rhs_scales, column, index)
                        })
                        .sum::<f32>();
                    expected[row * n + column] = sum * factor;
                }
            }

            // NVFP4 stores two codes per byte with the first in the low half. MXFP8 stores each value as one `f8e4m3fn`
            // byte.
            let packed = |codes: &[u8]| match block_size {
                16 => codes.chunks(2).map(|pair| pair[0] | pair[1] << 4).collect::<Vec<_>>(),
                _ => codes.iter().map(|&code| MAGNITUDES[code as usize % 8] | (code / 8) << 7).collect(),
            };
            let bytes = |scales: &[usize]| scales.iter().map(|&index| scale_codes[index]).collect::<Vec<_>>();
            let mut buffers = vec![packed(&lhs_codes), bytes(&lhs_scales), packed(&rhs_codes), bytes(&rhs_scales)];
            let mut types = buffers
                .iter()
                .zip([m, m, n, n])
                .map(|(buffer, rows)| ArrayType::new_static(DataType::U8, [1, rows, buffer.len() / rows]))
                .collect::<Vec<_>>();
            for scale in global_scales.into_iter().flatten() {
                buffers.push(scale.to_ne_bytes().to_vec());
                types.push(ArrayType::scalar(DataType::F32));
            }
            let staged = StagedFunction::<Session, Vec<Type>, Vec<Type>>::stage(
                |_, _, arguments| {
                    let arguments = arguments.project_parameters::<ArrayType>()?;
                    let function = composite(move |arguments: Vec<Tracer>| {
                        let quantized = |side: usize, rows: usize| {
                            let elements =
                                arguments[2 * side].bitcast_element_type(element_type)?.reshape([1, rows, k])?;
                            let scales = arguments[2 * side + 1].bitcast_element_type(scale_type)?;
                            let value = BlockQuantizedValue::new(elements, scales);
                            Ok::<_, ProgramError>(match arguments.get(4 + side) {
                                Some(scale) => value.with_global_scale(scale.clone()),
                                None => value,
                            })
                        };
                        let (lhs, rhs) = (quantized(0, m)?, quantized(1, n)?);
                        let dimensions = DotDimensionNumbers::new(vec![2], vec![2], vec![0], vec![0]);
                        Ok(vec![
                            scaled_matmul(&lhs, &rhs, &dimensions, DataType::F32, DataType::F32)?.unwrap(),
                            scaled_matmul(&lhs, &rhs, &dimensions, DataType::F32, DataType::BF16)?.unwrap(),
                        ])
                    });
                    Ok(function.call(arguments)?.into_iter().map(|output| output.into_value()).collect())
                },
                vec![],
                types.iter().cloned().map(Type::from).collect(),
                CompilationOptions::new(session.mesh([])?),
            )
            .unwrap();
            let executable = staged.lower(&session)?.compile(&session)?.into_executable();
            let inputs = types
                .iter()
                .zip(&buffers)
                .map(|(ty, bytes)| {
                    Ok(XlaValue::Array(XlaArray::from_host_buffer(&session, ty.clone(), None, None, bytes)?))
                })
                .collect::<Result<Vec<_>, XlaError>>()?;
            let outputs = executable.execute(&session, inputs)?;
            let XlaValue::Array(single) = &outputs[0] else { panic!("expected an array output") };
            let single = single.copy_to_host()?;
            assert_eq!(single.elements::<f32>()?, expected);

            // The `bf16` result rounds the scaled `f32` result once.
            let XlaValue::Array(rounded) = &outputs[1] else { panic!("expected an array output") };
            assert_eq!(rounded.copy_to_host()?, single.convert_element_type(DataType::BF16).unwrap());
        }

        Ok(())
    }
}
