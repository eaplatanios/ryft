//! NVFP4 matrix products of [cuBLASLt](https://docs.nvidia.com/cuda/cublas/#using-the-cublaslt-api) on resident XLA
//! buffers.
//!
//! [`scaled_matmul`] stages a custom call that contracts two block-quantized matrices and writes the result at its
//! final data type. The product of the two global scales reaches cuBLASLt as a device-resident factor, so no `f32`
//! result is stored, scaled and converted in a separate pass. The CUDA kernel runtime registers the handler and
//! loads the library when a program first executes such a call. A session keeps one library handle per CUDA
//! context, because releasing a handle waits for the device.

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
    FfiBuffer, FfiBufferType, FfiCallFrame, FfiError, FfiExecutionStage, FfiHandler, FfiInput, FfiOutput, FfiTypeId,
    XLA_FFI_CallFrame, XLA_FFI_Error,
};
use ryft_xla::{CustomCallOperationExtension, FfiCallFrameExtension, RuntimeRequirement, Session};

use crate::CudaVersion;
use crate::ffi::{CUctx_st, CUstream_st, library_candidates};
use crate::xla::CUDA_KERNEL_CUSTOM_CALL_TARGET;

/// Value of a staged XLA program in which a [`ryft_core::BlockQuantizer`] stages its calls.
pub(super) type Tracer = DomainTracer<ProjectedContext<Session, ArrayType>>;

/// Custom call target of the cuBLASLt product of two NVFP4 matrices.
pub(super) const SCALED_MATMUL_CUSTOM_CALL_TARGET: &str = "ryft.cuda.cublaslt.scaled_matmul";

/// Name of the native type through which the product handler borrows its [`CublasLtRuntime`].
pub(super) const CUBLASLT_RUNTIME_TYPE_NAME: &str = "ryft.cuda.cublaslt.runtime";

/// Type ID under which a session supplies its [`CublasLtRuntime`] to the product handler.
pub(super) const CUBLASLT_RUNTIME_TYPE_ID: FfiTypeId = FfiTypeId::from_name(CUBLASLT_RUNTIME_TYPE_NAME);

/// Number of contracted elements that one tile of block scales covers. cuBLASLt accepts NVFP4 inputs whose
/// contracted extent is a multiple of it.
const TILE_COLUMNS: usize = 64;

/// Number of rows that one tile of block scales covers.
pub(super) const TILE_ROWS: usize = 128;

/// `CUBLAS_STATUS_SUCCESS`.
const SUCCESS: i32 = 0;

/// `CUBLAS_OP_T`.
const OPERATION_TRANSPOSE: i32 = 1;

/// `CUBLAS_COMPUTE_32F`.
const COMPUTE_32F: i32 = 68;

/// `CUDA_R_32F`.
const DATA_TYPE_32F: i32 = 0;

/// `CUDA_R_16BF`.
const DATA_TYPE_16BF: i32 = 14;

/// `CUDA_R_4F_E2M1`.
const DATA_TYPE_4F_E2M1: i32 = 33;

/// `CUBLASLT_POINTER_MODE_DEVICE`.
const POINTER_MODE_DEVICE: i32 = 1;

/// `CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3`.
const MATRIX_SCALE_VEC16_UE4M3: i32 = 1;

/// `CUBLASLT_MATMUL_DESC_POINTER_MODE`.
const DESCRIPTOR_POINTER_MODE: i32 = 2;

/// `CUBLASLT_MATMUL_DESC_TRANSA`.
const DESCRIPTOR_TRANSPOSE_A: i32 = 3;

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

/// Loaded cuBLASLt entry points and the driver entry points that select the context of a handle. The libraries
/// stay loaded for as long as their function pointers exist.
struct CublasLt {
    /// Keeps cuBLASLt loaded for the lifetime of its function pointers.
    _library: Library,

    /// Keeps the CUDA driver loaded for the lifetime of its function pointers.
    _driver: Library,

    /// `cuCtxGetCurrent`.
    context_get_current: unsafe extern "C" fn(*mut *mut CUctx_st) -> i32,

    /// `cuCtxPushCurrent`.
    context_push_current: unsafe extern "C" fn(*mut CUctx_st) -> i32,

    /// `cuCtxPopCurrent`.
    context_pop_current: unsafe extern "C" fn(*mut *mut CUctx_st) -> i32,

    /// `cuStreamGetCtx`.
    stream_get_context: unsafe extern "C" fn(*mut CUstream_st, *mut *mut CUctx_st) -> i32,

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
            FfiError::unavailable(format!("failed to {what} for NVFP4 matrix products: {error}"))
        };

        // SAFETY: Load only the vendor library of the PJRT plugin's CUDA version from the trusted search path.
        let library = unsafe { Library::new(&name) }.map_err(|error| unavailable(&format!("load `{name}`"), error))?;

        // The PJRT plugin has already loaded the driver, so this returns the same library.
        let driver = library_candidates()
            .iter()
            // SAFETY: Load only the system CUDA driver from the trusted search path.
            .find_map(|&name| unsafe { Library::new(name) }.ok())
            .ok_or_else(|| FfiError::unavailable("failed to load the CUDA driver for NVFP4 matrix products"))?;

        macro_rules! symbol {
            ($library:ident, $symbol:literal) => {
                // SAFETY: The field types match the declarations in `cublasLt.h` and `cuda.h`. The table retains
                // both libraries.
                *unsafe { $library.get(concat!($symbol, "\0").as_bytes()) }
                    .map_err(|error| unavailable(concat!("resolve `", $symbol, "`"), error))?
            };
            ($symbol:literal) => {
                symbol!(library, $symbol)
            };
        }

        let context_get_current = symbol!(driver, "cuCtxGetCurrent");
        let context_push_current = symbol!(driver, "cuCtxPushCurrent_v2");
        let context_pop_current = symbol!(driver, "cuCtxPopCurrent_v2");
        let stream_get_context = symbol!(driver, "cuStreamGetCtx");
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
            _driver: driver,
            context_get_current,
            context_push_current,
            context_pop_current,
            stream_get_context,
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
        Err(if status == 15 { FfiError::unimplemented(message) } else { FfiError::internal(message) })
    }
}

/// Library handle of one CUDA context. The mutex that holds it serializes the products of that context, so no two
/// threads use the handle at the same time.
struct Handle(*mut CublasLtContext);

// SAFETY: A cuBLASLt handle may be used from any thread on which its CUDA context is current.
unsafe impl Send for Handle {}

/// Session state of the cuBLASLt products. It loads the library when a program first needs it, so sessions
/// that never execute a product do not require cuBLASLt.
pub(super) struct CublasLtRuntime {
    /// CUDA version of the PJRT plugin, which selects the library.
    version: CudaVersion,

    /// Entry points of the library, or the error of the attempt to load it.
    api: OnceLock<Result<CublasLt, FfiError>>,

    /// Library handles by the address of their CUDA context. Creating a handle allocates device resources and
    /// releasing one waits for the device, so each context keeps its handle until the session ends.
    handles: Mutex<HashMap<usize, Arc<Mutex<Handle>>>>,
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

    /// Returns the library handle of the CUDA context that is current on the calling thread, creating it on the
    /// first call for that context. `stream` is the live stream of the invocation, which must belong to that
    /// context.
    fn handle(&self, stream: *mut CUstream_st) -> Result<Arc<Mutex<Handle>>, FfiError> {
        let api = self.api()?;
        let mut context = ptr::null_mut();

        // SAFETY: The output slot is live.
        let status = unsafe { (api.context_get_current)(&mut context) };
        if status != 0 || context.is_null() {
            return Err(FfiError::failed_precondition("cuBLASLt product requires a current CUDA context"));
        }

        let mut stream_context = ptr::null_mut();

        // SAFETY: The stream of the invocation is live and the output slot is valid.
        let status = unsafe { (api.stream_get_context)(stream, &mut stream_context) };
        if status != 0 || stream_context != context {
            return Err(FfiError::failed_precondition(
                "cuBLASLt product requires a stream of the current CUDA context",
            ));
        }

        let mut handles = self.handles.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(handle) = handles.get(&(context as usize)) {
            return Ok(Arc::clone(handle));
        }

        let mut handle = ptr::null_mut();

        // SAFETY: The output slot is live and the context of the handle is current.
        api.check(unsafe { (api.create)(&mut handle) }, "cublasLtCreate")?;
        let handle = Arc::new(Mutex::new(Handle(handle)));
        handles.insert(context as usize, Arc::clone(&handle));
        Ok(handle)
    }
}

impl Drop for CublasLtRuntime {
    fn drop(&mut self) {
        let handles = std::mem::take(self.handles.get_mut().unwrap_or_else(PoisonError::into_inner));
        let Some(Ok(api)) = self.api.get() else { return };
        for (context, handle) in handles {
            let handle = handle.lock().unwrap_or_else(PoisonError::into_inner).0;
            let mut previous = ptr::null_mut();

            // SAFETY: The PJRT client, which outlives every session, keeps the context alive. An invocation
            // retains this state, so no product uses the handle anymore. Releasing the handle with its context
            // current waits for the work that the products enqueued. A handle whose context cannot be selected
            // stays allocated.
            unsafe {
                if (api.context_push_current)(context as *mut CUctx_st) == 0 {
                    (api.destroy)(handle);
                    (api.context_pop_current)(&mut previous);
                }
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
                (self.api.preference_destroy)(self.preference);
            }
            for layout in self.layouts {
                if !layout.is_null() {
                    (self.api.layout_destroy)(layout);
                }
            }
            if !self.descriptor.is_null() {
                (self.api.descriptor_destroy)(self.descriptor);
            }
        }
    }
}

/// Returns the number of bytes of the tiled block scales of a matrix with `rows` rows and `columns` contracted
/// elements.
pub(super) const fn tiled_scale_count(rows: usize, columns: usize) -> usize {
    rows.div_ceil(TILE_ROWS) * (columns / TILE_COLUMNS) * 512
}

/// Arranges the block scales `[1, rows, blocks]` of a matrix in the order in which cuBLASLt reads the scales of
/// 16-element blocks, and returns them as a vector. A tile holds the scales of 128 rows and 4 consecutive blocks.
/// Within a tile, the scale of block `b` in row `r` has the offset `16 * (r % 32) + 4 * (r / 32) + b`. Tiles are
/// ordered by their rows and then by their blocks. Rows that complete the last tiles hold zeros.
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
        let zero = scales.domain().fill(&ArrayType::scalar(scales.r#type().data_type()), 0.0f64)?;
        scales.pad(&zero, &[0; 3], &[0, (tiles * TILE_ROWS - rows) as i64, 0], &[0; 3])?
    };
    scales
        .reshape([tiles, 4, 32, blocks / 4, 4])?
        .transpose([0, 3, 2, 1, 4])?
        .reshape([tiles * (blocks / 4) * 512])
}

/// Returns the block scales `[1, rows, blocks]` of a matrix from the vector that [`tile_scales`] produces for it.
/// The matrix must consist of complete tiles. The compiler removes this rearrangement when [`tile_scales`]
/// follows it, so scales that a kernel writes in tiles reach a product without a copy.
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

/// Returns `true` for an array that is whole on each device, in device memory and in row-major order, which is
/// what a handler that receives local buffers requires.
pub(super) fn is_whole_device_array(ty: &ArrayType) -> bool {
    let partitioned = ty.sharding().is_some_and(|sharding| {
        sharding.dimensions().iter().any(|axis| *axis != ShardingDimension::Replicated)
            || !sharding.reduced_axes().is_empty()
            || !sharding.unreduced_axes().is_empty()
    });
    ty.memory() == Memory::Device && ty.has_contiguous_row_major_layout() && !partitioned
}

/// Stages the product `[1, M, K] × [1, N, K] → [1, M, N]` of two NVFP4 matrices with cuBLASLt, which accumulates
/// in `f32`, multiplies by both global scales and writes the result at `data_type`. The rounding equals that of
/// an `f32` result that is scaled and then converted.
///
/// Returns `Ok(None)` for a contraction that this call does not accept. It requires unsharded or replicated device
/// arrays that are not empty, `f4e2m1fn` elements with one `f8e4m3fn` scale per 16 contracted elements, a contracted
/// extent that is a multiple of 64, scalar `f32` global scales, accumulation in `f32` and a `bf16` or `f32` result.
pub(super) fn scaled_matmul(
    lhs: &BlockQuantizedValue<Tracer>,
    rhs: &BlockQuantizedValue<Tracer>,
    dimensions: &DotDimensionNumbers,
    accumulation_type: DataType,
    data_type: DataType,
) -> Result<Option<Tracer>, ProgramError> {
    if *dimensions != DotDimensionNumbers::new(vec![2], vec![2], vec![0], vec![0])
        || accumulation_type != DataType::F32
        || !matches!(data_type, DataType::BF16 | DataType::F32)
    {
        return Ok(None);
    }
    let (Some(lhs_scale), Some(rhs_scale)) = (&lhs.global_scale, &rhs.global_scale) else { return Ok(None) };

    // The handler receives local buffers, so every operand must be whole on each device.
    let values = [&lhs.elements, &rhs.elements, &lhs.scales, &rhs.scales, lhs_scale, rhs_scale];
    if !values.into_iter().all(|value| is_whole_device_array(&value.r#type())) {
        return Ok(None);
    }

    let shape = |value: &Tracer| value.r#type().static_dimensions().unwrap_or_default();
    let (lhs_shape, rhs_shape) = (shape(&lhs.elements), shape(&rhs.elements));
    let (&[1, m, k], &[1, n, rhs_k]) = (lhs_shape.as_slice(), rhs_shape.as_slice()) else { return Ok(None) };
    let quantized = |side: &BlockQuantizedValue<Tracer>, rows: usize| {
        side.elements.r#type().data_type() == DataType::F4E2M1FN
            && side.scales.r#type().data_type() == DataType::F8E4M3FN
            && shape(&side.scales) == [1, rows, k / 16]
            && side
                .global_scale
                .as_ref()
                .is_some_and(|scale| scale.r#type().rank() == 0 && scale.r#type().data_type() == DataType::F32)
    };

    let empty = m == 0 || n == 0 || k == 0;
    if k != rhs_k || empty || !k.is_multiple_of(TILE_COLUMNS) || !quantized(lhs, m) || !quantized(rhs, n) {
        return Ok(None);
    }

    // The first factor is the product of both global scales. The second is the zero that multiplies the previous
    // contents of the result.
    let alpha = lhs_scale.mul(rhs_scale)?.reshape([1])?;
    let zero = alpha.domain().fill(&ArrayType::new_static(DataType::F32, [1]), 0.0f64)?;
    let factors = Tracer::concatenate(&[alpha, zero], 0)?;
    let (lhs_scales, rhs_scales) = (tile_scales(&lhs.scales)?, tile_scales(&rhs.scales)?);
    let operation =
        CustomCallOperation::new(SCALED_MATMUL_CUSTOM_CALL_TARGET, vec![ArrayType::new_static(data_type, [1, m, n])])
            .with_runtime_requirements([RuntimeRequirement::builtin(CUDA_KERNEL_CUSTOM_CALL_TARGET)])
            .map_err(ProgramError::custom)?;
    let inputs = [&lhs.elements, &rhs.elements, &lhs_scales, &rhs_scales, &factors];
    Ok(Tracer::custom_call(&operation, inputs)?.pop())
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

/// Returns the extents of a buffer as `usize` values.
fn extents(buffer: &FfiBuffer<'_>) -> Result<Vec<usize>, FfiError> {
    buffer
        .dimensions()
        .iter()
        .map(|&extent| usize::try_from(extent))
        .collect::<Result<_, _>>()
        .map_err(|_| FfiError::invalid_argument("cuBLASLt buffer has a negative extent"))
}

/// Enqueues the product of a [`SCALED_MATMUL_CUSTOM_CALL_TARGET`] call on the invocation's stream.
fn execute_scaled_matmul(frame: &FfiCallFrame<'_>) -> Result<(), FfiError> {
    let (context, data) = frame.session_runtime_data(CUBLASLT_RUNTIME_TYPE_ID, "cuBLASLt")?;

    // SAFETY: The invocation retains the state that the CUDA kernel runtime registered under this type ID.
    let runtime = unsafe { &*data.cast::<CublasLtRuntime>() };
    let api = runtime.api()?;

    if frame.input_count() != 5 || frame.output_count() != 1 {
        return Err(FfiError::invalid_argument("cuBLASLt product requires five inputs and one output"));
    }
    let FfiInput::Buffer { buffer: lhs } = frame.input(0)?;
    let lhs_shape = extents(&lhs)?;
    let FfiInput::Buffer { buffer: rhs } = frame.input(1)?;
    let rhs_shape = extents(&rhs)?;
    let (&[1, m, k], &[1, n, rhs_k]) = (lhs_shape.as_slice(), rhs_shape.as_slice()) else {
        return Err(FfiError::invalid_argument("cuBLASLt product requires matrices with a batch extent of one"));
    };
    if k != rhs_k || k == 0 || !k.is_multiple_of(TILE_COLUMNS) || m == 0 || n == 0 {
        return Err(FfiError::invalid_argument(
            "cuBLASLt product requires equal contracted extents that are positive multiples of 64",
        ));
    }
    let lhs = input(frame, 0, FfiBufferType::F4E2M1FN, &[1, m, k])?;
    let rhs = input(frame, 1, FfiBufferType::F4E2M1FN, &[1, n, k])?;
    let lhs_scales = input(frame, 2, FfiBufferType::F8E4M3FN, &[tiled_scale_count(m, k)])?;
    let rhs_scales = input(frame, 3, FfiBufferType::F8E4M3FN, &[tiled_scale_count(n, k)])?;
    let factors = input(frame, 4, FfiBufferType::F32, &[2])?;
    let FfiOutput::Buffer { buffer: output } = frame.output(0)?;
    let output_type = match output.element_type() {
        FfiBufferType::BF16 => DATA_TYPE_16BF,
        FfiBufferType::F32 => DATA_TYPE_32F,
        _ => return Err(FfiError::invalid_argument("cuBLASLt product requires a `bf16` or `f32` result")),
    };
    output.validate_type_and_shape(output.element_type(), &[1, m, n], "cuBLASLt")?;

    // SAFETY: Only the addresses are read. XLA keeps the allocations live through the work on its stream.
    let (lhs, rhs, lhs_scales, rhs_scales, factors, output) =
        unsafe { (lhs.data(), rhs.data(), lhs_scales.data(), rhs_scales.data(), factors.data(), output.data()) };
    let stream = context.stream()?.cast::<CUstream_st>();
    if [lhs, rhs, lhs_scales, rhs_scales, factors, output].iter().any(|address| address.is_null()) || stream.is_null() {
        return Err(FfiError::invalid_argument("cuBLASLt product requires device buffers and a stream"));
    }

    // The invocation's CUDA context is current. Holding its handle serializes the products of the context.
    let shared = runtime.handle(stream)?;
    let guard = shared.lock().unwrap_or_else(PoisonError::into_inner);
    let handle = guard.0;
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
        let (transpose, pointer_mode, scale_mode) =
            (OPERATION_TRANSPOSE, POINTER_MODE_DEVICE, MATRIX_SCALE_VEC16_UE4M3);
        set(product.descriptor, DESCRIPTOR_TRANSPOSE_A, (&raw const transpose).cast(), integer)?;
        set(product.descriptor, DESCRIPTOR_POINTER_MODE, (&raw const pointer_mode).cast(), integer)?;
        set(product.descriptor, DESCRIPTOR_A_SCALE_MODE, (&raw const scale_mode).cast(), integer)?;
        set(product.descriptor, DESCRIPTOR_B_SCALE_MODE, (&raw const scale_mode).cast(), integer)?;
        let pointer = size_of::<*mut c_void>();
        set(product.descriptor, DESCRIPTOR_A_SCALE_POINTER, (&raw const rhs_scales).cast(), pointer)?;
        set(product.descriptor, DESCRIPTOR_B_SCALE_POINTER, (&raw const lhs_scales).cast(), pointer)?;

        let (m, n, k) = (m as u64, n as u64, k as u64);
        let layouts = [(DATA_TYPE_4F_E2M1, k, n), (DATA_TYPE_4F_E2M1, k, m), (output_type, n, m)];
        for (layout, (data_type, rows, columns)) in product.layouts.iter_mut().zip(layouts) {
            api.check(
                (api.layout_create)(layout, data_type, rows, columns, rows as i64),
                "cublasLtMatrixLayoutCreate",
            )?;
        }

        // The NVFP4 algorithms need no workspace, which keeps every allocation of the product in XLA's buffers.
        api.check((api.preference_create)(&mut product.preference), "cublasLtMatmulPreferenceCreate")?;
        let workspace = 0usize;
        api.check(
            (api.preference_set_attribute)(
                product.preference,
                PREFERENCE_MAX_WORKSPACE_BYTES,
                (&raw const workspace).cast(),
                size_of::<usize>(),
            ),
            "cublasLtMatmulPreferenceSetAttribute",
        )?;

        let [a, b, c] = product.layouts;
        let mut result = std::mem::zeroed::<CublasLtMatmulHeuristicResult>();
        let mut count = 0;
        api.check(
            (api.heuristic)(handle, product.descriptor, a, b, c, c, product.preference, 1, &mut result, &mut count),
            "cublasLtMatmulAlgoGetHeuristic",
        )?;
        if count == 0 || result.workspace_size != 0 {
            return Err(FfiError::unimplemented(
                "cuBLASLt has no NVFP4 algorithm without a workspace for this product",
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
/// `frame` must be a valid pointer to an XLA-owned [`XLA_FFI_CallFrame`] for the duration of this callback, as
/// required by [`FfiHandler::dispatch`] and [`FfiCallFrame::from_c_api`].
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
        Array, ConvertElementType, LogicalMesh, MeshAxis, MeshAxisType, ParameterProjection, Sharding, StagedFunction,
        composite,
    };
    use ryft_xla::{Array as XlaArray, CompilationOptions, Error as XlaError, Platform, Type, Value as XlaValue};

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

        // A device holds a replicated array as a whole, including when the array varies along a manual axis.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("a", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let replicated = Sharding::replicated(mesh.clone(), 3);
        assert!(is_whole_device_array(&matrix.clone().with_sharding(replicated.clone()).unwrap()));
        let varying = replicated.with_varying_manual_axes(["a"]).unwrap();
        assert!(is_whole_device_array(&matrix.clone().with_sharding(varying).unwrap()));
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
            ArrayType::new_static(DataType::F4E2M1FN, [1, 130, 32]),
            ArrayType::new_static(DataType::F8E4M3FN, [1, 130, 2]),
            ArrayType::new_static(DataType::F4E2M1FN, [1, 0, 64]),
            ArrayType::new_static(DataType::F8E4M3FN, [1, 0, 4]),
            ArrayType::scalar(DataType::F32),
            ArrayType::scalar(DataType::BF16),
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
                    ]: [Tracer; 10] = arguments.try_into().unwrap();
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

                    let single = scaled_matmul(&lhs, &rhs, &dimensions, DataType::F32, DataType::F32)?.unwrap();
                    assert_eq!(single.r#type().into_owned(), ArrayType::new_static(DataType::F32, [1, 130, 256]));
                    let output = product(&lhs, &rhs)?.unwrap();
                    assert_eq!(output.r#type().into_owned(), ArrayType::new_static(DataType::BF16, [1, 130, 256]));
                    Ok(vec![output, single])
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

    #[cfg(any(feature = "cuda-12", feature = "cuda-13"))]
    #[test]
    fn test_scaled_matmul_handler() -> Result<(), XlaError> {
        let Some((_, client)) = crate::xla::tests::cuda_client()? else {
            return Ok(());
        };

        // SAFETY: This test submits only cuBLASLt products.
        let provider = unsafe { crate::xla::runtime_provider() };
        let extensions = ryft_xla::RuntimeExtensions::new().with_provider(provider)?;
        let session = Session::builder().client(client).runtime_extensions(extensions).build()?;

        // Every value and scale is a power of two or a small multiple of one, so the products and their sums are
        // exact in `f32`. The left matrix has an incomplete tile of rows, and both have two tiles of blocks.
        const VALUES: [f32; 16] =
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];
        const SCALES: [(u8, f32); 4] = [(0x38, 1.0), (0x40, 2.0), (0x30, 0.5), (0x28, 0.25)];
        let (m, n, k) = (130, 256, 128);
        let codes = |rows: usize, seed: usize| {
            (0..rows * k).map(|index| ((index * 7 + index / k * 3 + seed) % 16) as u8).collect::<Vec<_>>()
        };
        let scales = |rows: usize, seed: usize| {
            (0..rows * k / 16).map(|index| (index * 5 + index / (k / 16) + seed) % 4).collect::<Vec<_>>()
        };
        let (lhs_codes, rhs_codes) = (codes(m, 1), codes(n, 4));
        let (lhs_scales, rhs_scales) = (scales(m, 0), scales(n, 3));
        let (lhs_scale, rhs_scale) = (0.5f32, 4.0f32);
        let value = |codes: &[u8], scales: &[usize], row: usize, column: usize| {
            VALUES[codes[row * k + column] as usize] * SCALES[scales[row * (k / 16) + column / 16]].1
        };
        let mut expected = vec![0.0f32; m * n];
        for row in 0..m {
            for column in 0..n {
                let sum = (0..k)
                    .map(|index| {
                        value(&lhs_codes, &lhs_scales, row, index) * value(&rhs_codes, &rhs_scales, column, index)
                    })
                    .sum::<f32>();
                expected[row * n + column] = sum * lhs_scale * rhs_scale;
            }
        }

        // The first element of each pair is in the low half of its byte.
        let packed = |codes: &[u8]| codes.chunks(2).map(|pair| pair[0] | pair[1] << 4).collect::<Vec<_>>();
        let bytes = |scales: &[usize]| scales.iter().map(|&index| SCALES[index].0).collect::<Vec<_>>();
        let types = [
            ArrayType::new_static(DataType::U8, [1, m, k / 2]),
            ArrayType::new_static(DataType::U8, [1, m, k / 16]),
            ArrayType::new_static(DataType::U8, [1, n, k / 2]),
            ArrayType::new_static(DataType::U8, [1, n, k / 16]),
            ArrayType::scalar(DataType::F32),
            ArrayType::scalar(DataType::F32),
        ];
        let staged = StagedFunction::<Session, Vec<Type>, Vec<Type>>::stage(
            |_, _, arguments| {
                let arguments = arguments.project_parameters::<ArrayType>()?;
                let function = composite(move |arguments: Vec<Tracer>| {
                    let quantized = |elements: &Tracer, scales: &Tracer, scale: &Tracer, rows: usize| {
                        let elements = elements.bitcast_element_type(DataType::F4E2M1FN)?.reshape([1, rows, k])?;
                        let scales = scales.bitcast_element_type(DataType::F8E4M3FN)?;
                        Ok::<_, ProgramError>(
                            BlockQuantizedValue::new(elements, scales).with_global_scale(scale.clone()),
                        )
                    };
                    let lhs = quantized(&arguments[0], &arguments[1], &arguments[4], m)?;
                    let rhs = quantized(&arguments[2], &arguments[3], &arguments[5], n)?;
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
        let buffers = [
            packed(&lhs_codes),
            bytes(&lhs_scales),
            packed(&rhs_codes),
            bytes(&rhs_scales),
            lhs_scale.to_ne_bytes().to_vec(),
            rhs_scale.to_ne_bytes().to_vec(),
        ];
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
        Ok(())
    }
}
